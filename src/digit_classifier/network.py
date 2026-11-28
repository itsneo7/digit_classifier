
"""
A modular, fully connected neural network implemented from scratch using NumPy.

Features:
- Configurable number of hidden layers
- He and Xavier weight initialization
- ReLU hidden activations
- Numerically stable softmax
- Cross-entropy loss
- Mini-batch gradient descent
- Adam optimizer
- L2 regularization
- Gradient clipping
- Validation monitoring and early stopping
- Model checkpointing

Dependencies:
    pip install numpy
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class MLPClassifier:
    """
    Multi-Layer Perceptron for multiclass classification.

    Architecture:
        Input
          |
        Dense + ReLU
          |
        Dense + ReLU
          |
        ...
          |
        Dense + Softmax
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        num_classes: int = 10,
        seed: int = 42,
        l2: float = 0.0,
    ):
        if input_dim < 1 or num_classes < 2:
            raise ValueError("input_dim must be positive and num_classes >= 2.")

        if any(
            not isinstance(dim, (int, np.integer)) or dim < 1
            for dim in hidden_dims
        ):
            raise ValueError("Every hidden layer must have a positive integer size.")

        if l2 < 0:
            raise ValueError("L2 regularization must be non-negative.")

        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.l2 = float(l2)

        self.rng = np.random.default_rng(self.seed)

        # Network dimensions
        dimensions = (
            self.input_dim,
            *self.hidden_dims,
            self.num_classes,
        )

        self._params = {}

        # Initialize weights and biases
        for i, (fan_in, fan_out) in enumerate(
            zip(dimensions[:-1], dimensions[1:])
        ):
            if i < len(dimensions) - 2:
                # He initialization for ReLU layers
                std = np.sqrt(2.0 / fan_in)
            else:
                # Xavier initialization for the output layer
                std = np.sqrt(2.0 / (fan_in + fan_out))

            self._params[f"W{i}"] = self.rng.normal(
                0.0, std, size=(fan_in, fan_out)
            )

            self._params[f"b{i}"] = np.zeros(fan_out, dtype=np.float64)

        # Adam optimizer state
        self._m = {
            key: np.zeros_like(value)
            for key, value in self._params.items()
        }

        self._v = {
            key: np.zeros_like(value)
            for key, value in self._params.items()
        }

        self._optimizer_step = 0

    # ---------------------------------------------------------
    # ACTIVATION FUNCTIONS
    # ---------------------------------------------------------

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        shifted = logits - np.max(logits, axis=1, keepdims=True)

        exp_values = np.exp(shifted)

        return exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

    # ---------------------------------------------------------
    # INPUT VALIDATION
    # ---------------------------------------------------------

    def _prepare_X(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array: (samples, features).")

        if X.shape[0] == 0 or X.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected non-empty input with {self.input_dim} features."
            )

        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinite values.")

        return X

    def _prepare_y(self, y: np.ndarray) -> np.ndarray:
        """
        Accept either:
            Integer labels: (samples,)
            One-hot labels: (samples, num_classes)
        """
        y = np.asarray(y)

        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()

        if y.ndim == 2:
            if y.shape[1] != self.num_classes:
                raise ValueError("One-hot labels have incorrect dimensions.")

            Y = y.astype(np.float64)

            if not np.isfinite(Y).all():
                raise ValueError("Labels contain NaN or infinite values.")

            if (
                np.any(Y < 0)
                or not np.allclose(Y.sum(axis=1), 1.0)
            ):
                raise ValueError("Each one-hot label row must sum to 1.")

            return Y

        if y.ndim != 1:
            raise ValueError("Labels must be integer indices or a 2D one-hot array.")

        if not np.issubdtype(y.dtype, np.integer):
            if (
                not np.issubdtype(y.dtype, np.number)
                or not np.isfinite(y).all()
                or not np.all(y == np.floor(y))
            ):
                raise ValueError("Integer class labels are required.")

        labels = y.astype(np.int64)

        if np.any(labels < 0) or np.any(labels >= self.num_classes):
            raise ValueError("Class labels are outside the valid range.")

        return np.eye(self.num_classes, dtype=np.float64)[labels]

    # ---------------------------------------------------------
    # FORWARD PROPAGATION
    # ---------------------------------------------------------

    def _forward(self, X: np.ndarray):
        """
        Returns:
            probabilities
            logits
            activations
            pre_activations
        """

        activations = [X]
        pre_activations = []

        # Hidden layers
        for i in range(len(self.hidden_dims)):
            W = self._params[f"W{i}"]
            b = self._params[f"b{i}"]

            z = activations[-1] @ W + b
            a = self.relu(z)

            pre_activations.append(z)
            activations.append(a)

        # Output layer
        output_idx = len(self.hidden_dims)

        W = self._params[f"W{output_idx}"]
        b = self._params[f"b{output_idx}"]

        logits = activations[-1] @ W + b
        probabilities = self.softmax(logits)

        return probabilities, logits, activations, pre_activations

    # ---------------------------------------------------------
    # LOSS FUNCTION
    # ---------------------------------------------------------

    def _compute_loss(
        self,
        logits: np.ndarray,
        Y: np.ndarray,
    ) -> float:
        """
        Cross-entropy loss calculated directly from logits.

        Includes L2 regularization on weights, not biases.
        """

        max_logits = np.max(logits, axis=1, keepdims=True)

        log_sum_exp = max_logits + np.log(
            np.sum(np.exp(logits - max_logits), axis=1, keepdims=True)
        )

        log_probs = logits - log_sum_exp

        cross_entropy = -np.sum(Y * log_probs) / len(Y)

        regularization = 0.5 * self.l2 * sum(
            np.sum(self._params[f"W{i}"] ** 2)
            for i in range(len(self.hidden_dims) + 1)
        )

        return float(cross_entropy + regularization)

    # ---------------------------------------------------------
    # BACKPROPAGATION
    # ---------------------------------------------------------

    def _compute_gradients(
        self,
        X: np.ndarray,
        Y: np.ndarray,
    ) -> dict[str, np.ndarray]:

        probabilities, logits, activations, pre_activations = (
            self._forward(X)
        )

        n = X.shape[0]

        # Softmax + cross-entropy derivative
        dz = (probabilities - Y) / n

        gradients = {}

        number_of_layers = len(self.hidden_dims) + 1

        # Work backwards through the network
        for i in reversed(range(number_of_layers)):

            W = self._params[f"W{i}"]

            gradients[f"W{i}"] = (
                activations[i].T @ dz + self.l2 * W
            )

            gradients[f"b{i}"] = np.sum(dz, axis=0)

            # Propagate error into preceding hidden layer
            if i > 0:
                da = dz @ W.T

                dz = da * (pre_activations[i - 1] > 0)

        return gradients

    # ---------------------------------------------------------
    # GRADIENT CLIPPING
    # ---------------------------------------------------------

    @staticmethod
    def _clip_gradients(
        gradients: dict[str, np.ndarray],
        max_norm: float | None,
    ) -> dict[str, np.ndarray]:

        if max_norm is None:
            return gradients

        total_norm = np.sqrt(
            sum(np.sum(g ** 2) for g in gradients.values())
        )

        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-12)

            gradients = {
                key: grad * scale
                for key, grad in gradients.items()
            }

        return gradients

    # ---------------------------------------------------------
    # ADAM OPTIMIZER
    # ---------------------------------------------------------

    def _adam_step(
        self,
        gradients: dict[str, np.ndarray],
        learning_rate: float,
        beta1: float,
        beta2: float,
        epsilon: float,
    ) -> None:

        self._optimizer_step += 1
        t = self._optimizer_step

        for key, parameter in self._params.items():

            grad = gradients[key]

            # First moment estimate
            self._m[key] = (
                beta1 * self._m[key]
                + (1.0 - beta1) * grad
            )

            # Second moment estimate
            self._v[key] = (
                beta2 * self._v[key]
                + (1.0 - beta2) * grad ** 2
            )

            # Bias correction
            m_hat = self._m[key] / (1.0 - beta1 ** t)
            v_hat = self._v[key] / (1.0 - beta2 ** t)

            # Parameter update
            parameter -= (
                learning_rate
                * m_hat
                / (np.sqrt(v_hat) + epsilon)
            )

    # ---------------------------------------------------------
    # EVALUATION
    # ---------------------------------------------------------

    def _evaluate_prepared(
        self,
        X: np.ndarray,
        Y: np.ndarray,
    ) -> dict[str, float]:

        probabilities, logits, _, _ = self._forward(X)

        loss = self._compute_loss(logits, Y)

        predictions = np.argmax(probabilities, axis=1)
        targets = np.argmax(Y, axis=1)

        accuracy = np.mean(predictions == targets)

        return {
            "loss": float(loss),
            "accuracy": float(accuracy),
        }

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> dict[str, float]:

        X = self._prepare_X(X)
        Y = self._prepare_y(y)

        if len(X) != len(Y):
            raise ValueError("X and y must contain the same number of samples.")

        return self._evaluate_prepared(X, Y)

    # ---------------------------------------------------------
    # TRAINING
    # ---------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        patience: int | None = 10,
        min_delta: float = 1e-4,
        max_grad_norm: float | None = 5.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        shuffle: bool = True,
        restore_best: bool = True,
        verbose: bool = True,
    ) -> dict[str, list[float]]:

        X = self._prepare_X(X)
        Y = self._prepare_y(y)

        if len(X) != len(Y):
            raise ValueError("X and y must contain the same number of samples.")

        if epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("Invalid epochs, batch_size, or learning_rate.")

        if not 0 < beta1 < 1 or not 0 < beta2 < 1 or epsilon <= 0:
            raise ValueError("Invalid Adam optimizer parameters.")

        if patience is not None and patience < 1:
            raise ValueError("patience must be positive or None.")

        if min_delta < 0:
            raise ValueError("min_delta must be non-negative.")

        if max_grad_norm is not None and max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None.")

        # Prepare validation data
        X_val, Y_val = None, None

        if validation_data is not None:
            X_val = self._prepare_X(validation_data[0])
            Y_val = self._prepare_y(validation_data[1])

            if len(X_val) != len(Y_val):
                raise ValueError("Validation X and y sizes do not match.")

        history = {
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }

        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0
        epochs_without_improvement = 0

        # Training loop
        for epoch in range(epochs):

            indices = self.rng.permutation(len(X)) if shuffle else np.arange(len(X))

            # Mini-batch training
            for start in range(0, len(X), batch_size):

                batch_indices = indices[start:start + batch_size]

                X_batch = X[batch_indices]
                Y_batch = Y[batch_indices]

                gradients = self._compute_gradients(
                    X_batch,
                    Y_batch,
                )

                gradients = self._clip_gradients(
                    gradients,
                    max_grad_norm,
                )

                self._adam_step(
                    gradients,
                    learning_rate,
                    beta1,
                    beta2,
                    epsilon,
                )

            # Training metrics
            train_metrics = self._evaluate_prepared(X, Y)

            history["loss"].append(train_metrics["loss"])
            history["accuracy"].append(train_metrics["accuracy"])

            # Validation metrics
            if X_val is not None:

                val_metrics = self._evaluate_prepared(X_val, Y_val)

                history["val_loss"].append(val_metrics["loss"])
                history["val_accuracy"].append(val_metrics["accuracy"])

                if val_metrics["loss"] < best_val_loss - min_delta:

                    best_val_loss = val_metrics["loss"]
                    best_epoch = epoch + 1
                    epochs_without_improvement = 0

                    # Save best model and optimizer state
                    best_state = {
                        "params": {
                            k: v.copy()
                            for k, v in self._params.items()
                        },
                        "m": {
                            k: v.copy()
                            for k, v in self._m.items()
                        },
                        "v": {
                            k: v.copy()
                            for k, v in self._v.items()
                        },
                        "step": self._optimizer_step,
                    }

                else:
                    epochs_without_improvement += 1

            # Training progress
            if verbose:
                message = (
                    f"Epoch {epoch + 1:03d}/{epochs} | "
                    f"Loss: {train_metrics['loss']:.5f} | "
                    f"Accuracy: {train_metrics['accuracy']:.4f}"
                )

                if X_val is not None:
                    message += (
                        f" | Val Loss: {val_metrics['loss']:.5f}"
                        f" | Val Accuracy: {val_metrics['accuracy']:.4f}"
                    )

                print(message)

            # Early stopping
            if (
                X_val is not None
                and patience is not None
                and epochs_without_improvement >= patience
            ):
                if verbose:
                    print("Early stopping triggered.")

                break

        # Restore best validation checkpoint
        if X_val is not None and restore_best and best_state is not None:

            for key in self._params:
                self._params[key][...] = best_state["params"][key]
                self._m[key][...] = best_state["m"][key]
                self._v[key][...] = best_state["v"][key]

            self._optimizer_step = best_state["step"]

            if verbose:
                print(f"Restored best model from epoch {best_epoch}.")

        return history

    # ---------------------------------------------------------
    # INFERENCE
    # ---------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._prepare_X(X)
        return self._forward(X)[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    # ---------------------------------------------------------
    # MODEL SUMMARY
    # ---------------------------------------------------------

    def summary(self) -> None:

        print("\nMODEL SUMMARY")
        print("=" * 45)

        dimensions = (
            self.input_dim,
            *self.hidden_dims,
            self.num_classes,
        )

        total_parameters = 0

        for i, (fan_in, fan_out) in enumerate(
            zip(dimensions[:-1], dimensions[1:])
        ):
            layer_parameters = fan_in * fan_out + fan_out
            total_parameters += layer_parameters

            activation = (
                "ReLU" if i < len(dimensions) - 2 else "Softmax"
            )

            print(
                f"Layer {i + 1}: "
                f"{fan_in} -> {fan_out} | "
                f"{activation} | "
                f"{layer_parameters:,} parameters"
            )

        print("-" * 45)
        print(f"Total parameters: {total_parameters:,}")
        print("=" * 45)

    # ---------------------------------------------------------
    # MODEL CHECKPOINTING
    # ---------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """
        Save model parameters, configuration and Adam state.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        metadata = {
            "format_version": 1,
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "num_classes": self.num_classes,
            "seed": self.seed,
            "l2": self.l2,
            "optimizer_step": self._optimizer_step,
        }

        checkpoint = {
            "metadata": np.array(json.dumps(metadata))
        }

        for key, value in self._params.items():
            checkpoint[key] = value

        for key, value in self._m.items():
            checkpoint[f"adam_m_{key}"] = value

        for key, value in self._v.items():
            checkpoint[f"adam_v_{key}"] = value

        with path.open("wb") as file:
            np.savez_compressed(file, **checkpoint)

        return path

    @classmethod
    def load(cls, path: str | Path) -> "MLPClassifier":
        """
        Restore a saved model and its optimizer state.
        """

        with np.load(path, allow_pickle=False) as data:

            metadata = json.loads(data["metadata"].item())

            if metadata.get("format_version") != 1:
                raise ValueError("Unsupported checkpoint format.")

            model = cls(
                input_dim=metadata["input_dim"],
                hidden_dims=tuple(metadata["hidden_dims"]),
                num_classes=metadata["num_classes"],
                seed=metadata["seed"],
                l2=metadata["l2"],
            )

            for key, parameter in model._params.items():

                if key not in data or data[key].shape != parameter.shape:
                    raise ValueError(f"Invalid or missing parameter: {key}")

                parameter[...] = data[key]

                m_key = f"adam_m_{key}"
                v_key = f"adam_v_{key}"

                if m_key in data:
                    model._m[key][...] = data[m_key]

                if v_key in data:
                    model._v[key][...] = data[v_key]

            model._optimizer_step = metadata["optimizer_step"]

        return model
