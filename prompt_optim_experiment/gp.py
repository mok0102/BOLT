"""Discrete candidate search with JoCo-style deep-kernel variational GP."""

from __future__ import annotations

import numpy as np

def prompt_features(ids: np.ndarray, token_embeddings: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64).reshape(-1, 4)
    return token_embeddings[ids].reshape(len(ids), -1).astype(np.float32)


def candidate_bank(rng: np.random.Generator, allowed: np.ndarray, observed: np.ndarray,
                   scores: np.ndarray, pool_size: int, trust_region_length: float = 0.8) -> np.ndarray:
    """JoCo discrete neighborhood: mutate tokens of the current incumbent."""
    seen = {tuple(map(int, row)) for row in observed}
    center = observed[int(np.argmax(scores))]
    mutation_prob = min(1.0, max(0.0, trust_region_length) / 4)
    candidates = []
    while len(candidates) < pool_size:
        row = np.asarray(center, dtype=np.int64).copy()
        mask = rng.random(4) < mutation_prob
        mask[int(rng.integers(4))] = True
        row[mask] = rng.choice(allowed, int(mask.sum()))
        key = tuple(map(int, row))
        if key not in seen:
            seen.add(key)
            candidates.append(key)
    return np.asarray(candidates, dtype=np.int64)


class DeepKernelGP:
    """JoCo GPModelDKL, trained incrementally on CLIP token-embedding vectors.

    The GP is task-local. Replaying observations rebuilds the same state after
    a resumed trajectory; no surrogate state needs to be serialized.
    """

    def __init__(self, token_embeddings: np.ndarray, *, seed: int,
                 hidden_dims: tuple[int, ...], learning_rate: float,
                 init_epochs: int, update_epochs: int, lookback: int):
        import torch
        import gpytorch
        from gpytorch.mlls import PredictiveLogLikelihood
        from prompt_optim_experiment.joco.models.gp_dkl import GPModelDKL

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gpytorch = gpytorch
        self.PredictiveLogLikelihood = PredictiveLogLikelihood
        self.GPModelDKL = GPModelDKL
        self.token_embeddings = token_embeddings
        self.hidden_dims = tuple(hidden_dims)
        self.learning_rate = learning_rate
        self.init_epochs = init_epochs
        self.update_epochs = update_epochs
        self.lookback = lookback
        self.seed = seed
        self.model = None
        self.mll = None
        self.trained_count = 0
        self.fit_count = 0

    def _fit(self, x: np.ndarray, y: np.ndarray, epochs: int) -> None:
        torch = self.torch
        inputs = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        self.model.train()
        self.model.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        generator = torch.Generator().manual_seed(self.seed + self.fit_count)
        self.fit_count += 1
        for _ in range(epochs):
            for indices in torch.randperm(len(targets), generator=generator).split(64):
                optimizer.zero_grad()
                loss = -self.mll(self.model(inputs[indices]), targets[indices])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
        self.model.eval()
        self.model.likelihood.eval()

    def update(self, observed: np.ndarray, scores: np.ndarray, init_size: int,
               batch_size: int = 1) -> None:
        """Train initial data once, then replay one update per acquired batch."""
        import torch

        observed = np.asarray(observed)
        scores = np.asarray(scores, dtype=np.float64)
        if len(observed) != len(scores) or len(scores) < init_size:
            raise ValueError("DKL needs matching observations and a complete initial pool")
        if self.model is None:
            x0 = torch.as_tensor(prompt_features(observed[:init_size], self.token_embeddings), dtype=torch.float32)
            # fork_rng keeps surrogate initialization from changing diffusion RNG.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                likelihood = self.gpytorch.likelihoods.GaussianLikelihood()
                self.model = self.GPModelDKL(x0, likelihood, hidden_dims=self.hidden_dims).to(self.device)
            self.mll = self.PredictiveLogLikelihood(
                self.model.likelihood, self.model, num_data=init_size)
            self._fit(x0.numpy(), scores[:init_size], self.init_epochs)
            self.trained_count = init_size
        while self.trained_count < len(scores):
            end = min(self.trained_count + batch_size, len(scores))
            start = max(0, end - self.lookback)
            x = prompt_features(observed[start:end], self.token_embeddings)
            y = scores[start:end]
            self._fit(x, y, self.update_epochs)
            self.trained_count = end

    def select_batch(self, candidates: np.ndarray, seed: int, batch_size: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Train the DKL GP before acquisition")
        torch = self.torch
        from botorch.generation import MaxPosteriorSampling
        x = torch.as_tensor(prompt_features(candidates, self.token_embeddings),
                            dtype=torch.float32, device=self.device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            with torch.no_grad(), self.gpytorch.settings.fast_pred_var():
                selected = MaxPosteriorSampling(self.model, replacement=False)(x, num_samples=batch_size)
        indices = torch.cdist(selected.reshape(batch_size, -1), x).argmin(dim=1)
        return candidates[indices.cpu().numpy()]

    def select(self, candidates: np.ndarray, seed: int) -> np.ndarray:
        return self.select_batch(candidates, seed, 1)[0]


class JoCoTurboBO:
    """The JoCo single-GP Turbo path, with BOLT supplying only initial tokens."""

    def __init__(self, objective, *, seed: int, batch_size: int,
                 hidden_dims: tuple[int, ...], learning_rate: float,
                 init_epochs: int, update_epochs: int, lookback: int):
        import torch
        import gpytorch
        from gpytorch.mlls import PredictiveLogLikelihood
        from prompt_optim_experiment.joco.models.gp_dkl import GPModelDKL
        from prompt_optim_experiment.joco.models.update_models import update_model
        from prompt_optim_experiment.joco.utils.turbo import TurboState, generate_batch, update_state_unconstrained

        self.torch = torch
        self.gpytorch = gpytorch
        self.PredictiveLogLikelihood = PredictiveLogLikelihood
        self.GPModelDKL = GPModelDKL
        self.update_model = update_model
        self.generate_batch = generate_batch
        self.update_state_unconstrained = update_state_unconstrained
        self.TurboState = TurboState
        self.objective = objective
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.hidden_dims = tuple(hidden_dims)
        self.learning_rate = learning_rate
        self.init_epochs = init_epochs
        self.update_epochs = update_epochs
        self.lookback = lookback
        self.model = None
        self.mll = None
        self.trained_count = 0
        self.state_count = 0
        self.state = TurboState(dim=objective.input_dim, batch_size=batch_size)

    def _x(self, ids: np.ndarray):
        ids = self.torch.as_tensor(ids, dtype=self.torch.long,
                                   device=self.objective.torch_device).reshape(-1, 4)
        with self.torch.no_grad():
            return self.objective.word_embedder(ids).reshape(len(ids), -1).float().cpu()

    def update(self, observed: np.ndarray, scores: np.ndarray, init_size: int,
               batch_size: int) -> None:
        if batch_size != self.batch_size:
            raise ValueError("JoCo Turbo batch size changed within a task")
        scores = np.asarray(scores, dtype=np.float32)
        if len(observed) != len(scores) or len(scores) < init_size:
            raise ValueError("JoCo Turbo needs a complete initial pool")
        x = self._x(observed)
        y = self.torch.as_tensor(scores, dtype=self.torch.float32)
        if self.model is None:
            likelihood = self.gpytorch.likelihoods.GaussianLikelihood().to(self.device)
            self.model = self.GPModelDKL(
                x[:min(init_size, 1024)].to(self.device),
                likelihood=likelihood, hidden_dims=self.hidden_dims).to(self.device)
            self.mll = self.PredictiveLogLikelihood(
                self.model.likelihood, self.model, num_data=init_size)
            self.model = self.update_model(
                self.model, self.mll, self.learning_rate,
                x[:init_size], y[:init_size], self.init_epochs, train_bsz=64)
            self.trained_count = init_size
            self.state_count = init_size
        while self.trained_count < len(scores):
            end = min(self.trained_count + batch_size, len(scores))
            if self.state_count < end:
                self.update_state(scores[self.trained_count:end])
            start = max(0, end - max(self.lookback, batch_size))
            self.model = self.update_model(
                self.model, self.mll, self.learning_rate,
                x[start:end], y[start:end], self.update_epochs, train_bsz=64)
            self.trained_count = end

    def update_state(self, scores: np.ndarray) -> None:
        values = self.torch.as_tensor(scores, dtype=self.torch.float32).reshape(-1, 1)
        self.state = self.update_state_unconstrained(self.state, values)
        self.state_count += len(values)
        if self.state.restart_triggered:
            self.state = self.TurboState(dim=self.objective.input_dim,
                                         batch_size=self.batch_size)

    def select_batch(self, observed: np.ndarray, scores: np.ndarray,
                     batch_size: int) -> np.ndarray:
        x = self._x(observed)
        y = self.torch.as_tensor(scores, dtype=self.torch.float32).reshape(-1, 1)
        selected_x = self.generate_batch(
            state=self.state, model=self.model, X=x, Y=y,
            batch_size=batch_size, acqf="ts", absolute_bounds=None,
            use_turbo=True, device=self.device,
            objective=self.objective, discrete_prompt=True)
        token_ids = self.objective.word_embeddings_to_token_ids(
            selected_x.reshape(-1, 4, self.objective.word_embedding_dim))
        return token_ids[:, 1:5].cpu().numpy().astype(np.int64)
