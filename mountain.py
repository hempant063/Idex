"""Guess a mountain's top view (height map) from its front view (skyline)."""
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.neural_network import MLPRegressor

SIZE = 32


def make_mountain(rng):
    """Random mountain made of 1-3 smooth peaks. Rows = depth, columns = width."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    height = np.zeros((SIZE, SIZE))
    for _ in range(rng.integers(1, 4)):
        cx, cy = rng.uniform(6, 26, size=2)
        spread = rng.uniform(3, 7)
        peak = rng.uniform(0.4, 1.0)
        bump = peak * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * spread ** 2))
        height = np.maximum(height, bump)
    return height


def front_view(height):
    """From the front, only the tallest point in each column is visible."""
    return height.max(axis=0)


@st.cache_resource(show_spinner="Training the model (first run only)...")
def train():
    rng = np.random.default_rng(42)
    mountains = np.array([make_mountain(rng) for _ in range(4000)])
    X = np.array([front_view(m) for m in mountains])
    Y = mountains.reshape(len(mountains), -1)
    model = MLPRegressor(hidden_layer_sizes=(128, 256), max_iter=60, random_state=42)
    model.fit(X[:3800], Y[:3800])
    error = np.abs(model.predict(X[3800:]) - Y[3800:]).mean()
    return model, error


st.title("Mountain: front view to top view")
model, error = train()
st.write(f"Average height error on unseen mountains: **{error:.3f}** (heights are 0 to 1)")

number = st.slider("Pick a test mountain", 1, 100, 1)
# Seeds from 1000 up give mountains the model did not train on
test = make_mountain(np.random.default_rng(1000 + number))
guess = model.predict(front_view(test)[None])[0].reshape(SIZE, SIZE).clip(0, 1)

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].fill_between(range(SIZE), front_view(test))
ax[0].set_title("Input: front view")
ax[0].set_ylim(0, 1)
for a, img, title in [(ax[1], test, "Actual top view"), (ax[2], guess, "Predicted top view")]:
    a.imshow(img, cmap="terrain", vmin=0, vmax=1, origin="lower")
    a.set_title(title)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)