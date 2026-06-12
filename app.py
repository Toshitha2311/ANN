import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, confusion_matrix
import seaborn as sns

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="ANN Explorer", page_icon="🧠", layout="wide")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Space+Grotesk:wght@500;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }
    .main { background: #0f0f1a; }
    .stApp { background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%); }
    .metric-card {
        background: rgba(99,102,241,0.12);
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .metric-card h4 { color: #a5b4fc; margin: 0; font-size: 0.85rem; letter-spacing: 0.05em; text-transform: uppercase; }
    .metric-card h2 { color: #e0e7ff; margin: 0.3rem 0 0; font-size: 2rem; }
    .section-title {
        color: #6366f1;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.75rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
    div[data-testid="stSidebar"] { background: #12122a; border-right: 1px solid rgba(99,102,241,0.2); }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
def relu(x):       return np.maximum(0, x)
def sigmoid(x):    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def tanh_fn(x):    return np.tanh(x)
def relu_deriv(x): return (x > 0).astype(float)
def sig_deriv(x):  s = sigmoid(x); return s * (1 - s)
def tanh_deriv(x): return 1 - np.tanh(x) ** 2

ACTIVATIONS = {"ReLU": (relu, relu_deriv), "Sigmoid": (sigmoid, sig_deriv), "Tanh": (tanh_fn, tanh_deriv)}

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

class SimpleANN:
    def __init__(self, layer_sizes, activation="ReLU", lr=0.01, task="classification"):
        self.layers = layer_sizes
        self.act, self.act_d = ACTIVATIONS[activation]
        self.lr = lr
        self.task = task
        self.weights, self.biases = [], []
        for i in range(len(layer_sizes) - 1):
            self.weights.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2/layer_sizes[i]))
            self.biases.append(np.zeros((1, layer_sizes[i+1])))
        self.history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}

    def forward(self, X):
        self.z_vals, self.a_vals = [], [X]
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = self.a_vals[-1] @ W + b
            self.z_vals.append(z)
            a = softmax(z) if (i == len(self.weights)-1 and self.task == "classification") else (z if (i == len(self.weights)-1 and self.task == "regression") else self.act(z))
            self.a_vals.append(a)
        return self.a_vals[-1]

    def backward(self, y):
        m = y.shape[0]
        if self.task == "classification":
            delta = self.a_vals[-1].copy()
            delta[np.arange(m), y] -= 1
            delta /= m
        else:
            delta = (self.a_vals[-1] - y.reshape(-1,1)) / m
        grads_w, grads_b = [], []
        for i in reversed(range(len(self.weights))):
            grads_w.insert(0, self.a_vals[i].T @ delta)
            grads_b.insert(0, delta.sum(axis=0, keepdims=True))
            if i > 0:
                delta = (delta @ self.weights[i].T) * self.act_d(self.z_vals[i-1])
        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * grads_w[i]
            self.biases[i]  -= self.lr * grads_b[i]

    def train(self, X, y, X_val, y_val, epochs=50, batch_size=32):
        for ep in range(epochs):
            idx = np.random.permutation(len(X))
            for s in range(0, len(X), batch_size):
                xb, yb = X[idx[s:s+batch_size]], y[idx[s:s+batch_size]]
                self.forward(xb); self.backward(yb)
            out = self.forward(X)
            out_v = self.forward(X_val)
            if self.task == "classification":
                loss   = -np.mean(np.log(out[np.arange(len(y)), y] + 1e-9))
                loss_v = -np.mean(np.log(out_v[np.arange(len(y_val)), y_val] + 1e-9))
                self.history["acc"].append(accuracy_score(y, out.argmax(1)))
                self.history["val_acc"].append(accuracy_score(y_val, out_v.argmax(1)))
            else:
                loss   = np.mean((out - y.reshape(-1,1))**2)
                loss_v = np.mean((out_v - y_val.reshape(-1,1))**2)
            self.history["loss"].append(loss)
            self.history["val_loss"].append(loss_v)

    def predict(self, X):
        out = self.forward(X)
        return out.argmax(1) if self.task == "classification" else out.flatten()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    task = st.selectbox("Task", ["Classification", "Regression"])
    st.markdown("---")
    st.markdown("**Architecture**")
    hidden_layers = st.slider("Hidden Layers", 1, 4, 2)
    neurons = st.slider("Neurons per Layer", 8, 128, 32, step=8)
    activation = st.selectbox("Activation", ["ReLU", "Sigmoid", "Tanh"])
    st.markdown("---")
    st.markdown("**Training**")
    lr       = st.select_slider("Learning Rate", [0.0001, 0.001, 0.01, 0.05, 0.1], value=0.01)
    epochs   = st.slider("Epochs", 10, 200, 50, step=10)
    bs       = st.select_slider("Batch Size", [16, 32, 64, 128], value=32)
    n_samples = st.slider("Dataset Samples", 200, 2000, 500, step=100)
    train_btn = st.button("🚀 Train Network")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🧠 Artificial Neural Network")
st.markdown("<p style='color:#94a3b8; margin-top:-0.5rem;'>Build, train, and visualise an ANN from scratch</p>", unsafe_allow_html=True)
st.markdown("---")

# ── Architecture diagram ──────────────────────────────────────────────────────
n_inputs  = 10 if task == "Classification" else 5
n_outputs = 3  if task == "Classification" else 1
layer_sizes = [n_inputs] + [neurons] * hidden_layers + [n_outputs]

fig_arch, ax = plt.subplots(figsize=(10, 3.5))
fig_arch.patch.set_facecolor("#12122a"); ax.set_facecolor("#12122a")
colors = ["#6366f1", *["#8b5cf6"]*hidden_layers, "#06b6d4"]
max_n  = max(min(n, 8) for n in layer_sizes)
for l, (size, col) in enumerate(zip(layer_sizes, colors)):
    display = min(size, 8)
    gap = max_n / (display + 1)
    for n in range(display):
        y = (n + 1) * gap - max_n / 2
        circle = plt.Circle((l, y), 0.28, color=col, zorder=3, linewidth=0)
        ax.add_patch(circle)
    if size > 8:
        ax.text(l, -max_n/2 - 0.6, f"+{size-8}", ha="center", color=col, fontsize=8)
    label = "Input" if l == 0 else ("Output" if l == len(layer_sizes)-1 else f"H{l}")
    ax.text(l, max_n/2 + 0.5, label, ha="center", color="#e2e8f0", fontsize=9)
    if l < len(layer_sizes) - 1:
        d1, d2 = min(layer_sizes[l], 8), min(layer_sizes[l+1], 8)
        g1, g2 = max_n/(d1+1), max_n/(d2+1)
        for a in range(d1):
            for b in range(d2):
                y1 = (a+1)*g1 - max_n/2; y2 = (b+1)*g2 - max_n/2
                ax.plot([l+0.28, l+0.72], [y1, y2], color="#334155", lw=0.4, zorder=1)
ax.set_xlim(-0.6, len(layer_sizes)-0.4)
ax.set_ylim(-max_n/2-1.2, max_n/2+1.2)
ax.axis("off")
st.pyplot(fig_arch, use_container_width=True)
plt.close()

# ── Training ──────────────────────────────────────────────────────────────────
if train_btn:
    with st.spinner("Training…"):
        if task == "Classification":
            X, y = make_classification(n_samples=n_samples, n_features=n_inputs, n_classes=3,
                                       n_informative=6, n_redundant=2, random_state=42)
        else:
            X, y = make_regression(n_samples=n_samples, n_features=n_inputs, noise=15, random_state=42)

        X = StandardScaler().fit_transform(X)
        X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        ann = SimpleANN(layer_sizes, activation, lr, task.lower())
        ann.train(X_tr, y_tr, X_val, y_val, epochs, bs)
        preds = ann.predict(X_val)

    # ── Metrics ───────────────────────────────────────────────────────────────
    st.markdown("### 📊 Results")
    c1, c2, c3 = st.columns(3)
    if task == "Classification":
        acc  = accuracy_score(y_val, preds)
        c1.markdown(f'<div class="metric-card"><h4>Val Accuracy</h4><h2>{acc:.1%}</h2></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h4>Final Train Loss</h4><h2>{ann.history["loss"][-1]:.4f}</h2></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h4>Parameters</h4><h2>{sum(w.size for w in ann.weights):,}</h2></div>', unsafe_allow_html=True)
    else:
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        c1.markdown(f'<div class="metric-card"><h4>RMSE</h4><h2>{rmse:.2f}</h2></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><h4>Final Train Loss</h4><h2>{ann.history["loss"][-1]:.4f}</h2></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><h4>Parameters</h4><h2>{sum(w.size for w in ann.weights):,}</h2></div>', unsafe_allow_html=True)

    # ── Plots ─────────────────────────────────────────────────────────────────
    st.markdown("### 📈 Training Curves")
    col1, col2 = st.columns(2)

    def styled_fig():
        f, a = plt.subplots(figsize=(5.5, 3.2))
        f.patch.set_facecolor("#12122a"); a.set_facecolor("#12122a")
        a.tick_params(colors="#94a3b8"); a.spines[:].set_color("#334155")
        a.xaxis.label.set_color("#94a3b8"); a.yaxis.label.set_color("#94a3b8")
        return f, a

    with col1:
        f, a = styled_fig()
        a.plot(ann.history["loss"],     color="#6366f1", label="Train")
        a.plot(ann.history["val_loss"], color="#06b6d4", label="Val", linestyle="--")
        a.set_xlabel("Epoch"); a.set_ylabel("Loss"); a.set_title("Loss", color="#e2e8f0")
        a.legend(facecolor="#1e1e3f", labelcolor="#e2e8f0", edgecolor="#334155")
        st.pyplot(f, use_container_width=True); plt.close()

    with col2:
        if task == "Classification":
            f, a = styled_fig()
            a.plot(ann.history["acc"],     color="#10b981", label="Train")
            a.plot(ann.history["val_acc"], color="#f59e0b", label="Val", linestyle="--")
            a.set_xlabel("Epoch"); a.set_ylabel("Accuracy"); a.set_title("Accuracy", color="#e2e8f0")
            a.legend(facecolor="#1e1e3f", labelcolor="#e2e8f0", edgecolor="#334155")
            st.pyplot(f, use_container_width=True); plt.close()
        else:
            f, a = styled_fig()
            a.scatter(y_val[:100], preds[:100], color="#6366f1", alpha=0.6, s=20)
            mn, mx = min(y_val.min(), preds.min()), max(y_val.max(), preds.max())
            a.plot([mn,mx],[mn,mx], color="#f59e0b", lw=1.5, linestyle="--")
            a.set_xlabel("Actual"); a.set_ylabel("Predicted"); a.set_title("Pred vs Actual", color="#e2e8f0")
            st.pyplot(f, use_container_width=True); plt.close()

    if task == "Classification":
        st.markdown("### 🔲 Confusion Matrix")
        f, a = styled_fig()
        cm = confusion_matrix(y_val, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=a,
                    linewidths=0.5, linecolor="#334155",
                    annot_kws={"color":"#e2e8f0"}, cbar=False)
        a.set_xlabel("Predicted", color="#94a3b8"); a.set_ylabel("Actual", color="#94a3b8")
        a.set_title("Confusion Matrix", color="#e2e8f0")
        st.pyplot(f, use_container_width=True); plt.close()
else:
    st.info("👈 Configure your network in the sidebar and click **Train Network** to begin.")