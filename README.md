# Gradient descent convergence visualizer

A static page (HTML, CSS, vanilla JS, Plotly from CDN). Pick a machine learning model and one or more optimizers; the page draws the model's cost J(w, b) over its two parameters and each optimizer's path.

**Models (16):** linear, ridge, lasso, elastic net, Huber, log-cosh, quantile, polynomial and Poisson regression; logistic, softmax (3 classes), SVM squared hinge, SVM hinge, exponential loss and perceptron classification; a tiny non-convex neural net ŷ = w·tanh(b·x).

**Optimizers (10):** gradient descent, mini-batch SGD, momentum, Nesterov, Adagrad, RMSProp, Adam, Newton's method, BFGS, and GNA (Algorithm 5: fractional-memory accelerated method; inputs σ > 0, α ≥ 3, 0 < γ ≤ 1).

GNA notes: x0 = x1 = the start point; σ_k = σ(k+α−1)/k; the gradient term is applied as −a4·∇f(y_k) (a descent step; the + in the source would climb); the memory term keeps the + sign as written.

**Charts:** 3D cost surface with paths, a convexity slice with chord test and Hessian eigenvalues, contours with paths (the zigzag), and J − J* per iteration on a log scale.

## Files
- `index.html` – layout and controls
- `style.css` – styles (light and dark)
- `optim.js` – data, cost functions (value, gradient, Hessian) and optimizers; no DOM, testable in Node
- `app.js` – UI, 2D charts and the descent animation
- `surface3d.js` – the 3D cost surface, drawn on a plain canvas (no WebGL needed)
- `plotly-2.35.2.min.js` – local copy of Plotly, loaded only if the CDN is unreachable

## Install as an app
Once the site is on GitHub Pages it is an installable app (PWA) that works offline after the first visit:
- **Desktop (Chrome/Edge):** click the install icon in the address bar, or the **Install app** button in the side panel.
- **Android (Chrome):** menu → *Install app* / *Add to Home screen*.
- **iPhone/iPad (Safari):** Share → *Add to Home Screen*.

Files: `manifest.webmanifest` (name, icons, colors), `sw.js` (offline cache; bump `VERSION` when you change any file), `icons/`.

## Run locally
Open `index.html` in a browser (no offline/install there), or run `python3 -m http.server` and go to http://localhost:8000.

## Deploy on GitHub Pages
Push these files to the root of a repo, then Settings → Pages → Deploy from a branch → `main` / root.
