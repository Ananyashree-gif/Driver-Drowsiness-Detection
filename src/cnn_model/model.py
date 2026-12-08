"""DD-AI-STYLE CNN (our implementation of the layout described by Florez et al., 2024).

IMPORTANT: this is NOT claimed to be the exact original DD-AI network. The paper does not
specify every parameter, so the items below are OUR assumptions:

  * kernel size 3x3, padding "same", stride 1 for every convolution
  * order: Conv-Conv-MaxPool-Conv-MaxPool (3 convs, 2 pools) then Dropout(0.8)
  * the two Dropout(0.25) layers are placed consecutively after the 500-unit dense layer
  * Adam optimiser, categorical cross-entropy (training choice, see train.py)

TensorFlow is imported lazily inside ``build_model`` so the EAR app runs without it.
"""
from __future__ import annotations

INPUT_SHAPE = (64, 64, 3)
CLASS_NAMES = ["closed", "open"]       # softmax index 0 = closed, 1 = open

ARCHITECTURE_ASSUMPTIONS = [
    "Convolution kernel size 3x3, padding 'same', stride 1 (not specified in the paper).",
    "Layer order Conv-Conv-MaxPool-Conv-MaxPool-Dropout(0.8)-Flatten-Dense(500)-Dropout(0.25)x2-Dense(2).",
    "The two 0.25 dropout layers are consecutive (placement not specified in the paper).",
    "Adam optimiser and categorical cross-entropy are our training choices.",
]


def describe_architecture() -> list[tuple[str, str]]:
    """Layer list without needing TensorFlow (used by docs and tests)."""
    return [("Input", "64x64x3"), ("Conv2D", "50 filters, 3x3, same, ReLU"),
            ("Conv2D", "50 filters, 3x3, same, ReLU"), ("MaxPooling2D", "2x2"),
            ("Conv2D", "50 filters, 3x3, same, ReLU"), ("MaxPooling2D", "2x2"),
            ("Dropout", "0.8"), ("Flatten", ""), ("Dense", "500, ReLU"),
            ("Dropout", "0.25"), ("Dropout", "0.25"), ("Dense", "2, softmax")]


def expected_param_count(kernel: int = 3, filters: int = 50, dense: int = 500) -> int:
    """Analytic parameter count for the layout above (cross-checked against Keras when available)."""
    c1 = kernel * kernel * 3 * filters + filters
    c2 = kernel * kernel * filters * filters + filters
    c3 = c2
    flat = (INPUT_SHAPE[0] // 4) * (INPUT_SHAPE[1] // 4) * filters   # two 2x2 pools
    return c1 + c2 + c3 + flat * dense + dense + dense * 2 + 2


def build_model(learning_rate: float = 1e-3):
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise RuntimeError("TensorFlow is not installed. Run: pip install -r requirements-cnn.txt") from exc
    m = keras.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        layers.Conv2D(50, 3, padding="same", activation="relu"),
        layers.Conv2D(50, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(50, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Dropout(0.8),
        layers.Flatten(),
        layers.Dense(500, activation="relu"),
        layers.Dropout(0.25),
        layers.Dropout(0.25),
        layers.Dense(2, activation="softmax"),
    ], name="dd_ai_style_cnn")
    m.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="categorical_crossentropy",
              metrics=["accuracy"])
    return m
