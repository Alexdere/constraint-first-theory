# Interactive Web Labs (`web/`)

Standalone browser-ready HTML visualizations with built-in **Dark / Light theme toggling** (persisted via `localStorage`). No bundler, build step, or Node.js installation required.

## Available Apps

| Page | Best For | Description |
| :--- | :--- | :--- |
| [`index.html`](./index.html) | Everyone | Landing hub linking all four interactive apps and key repository files. |
| [`intuitive_constraint_guide.html`](./intuitive_constraint_guide.html) | Non-technical readers | 4-chapter plain-English visual guide (no Greek letters or equations in the main UI): animations, 3 hands-on playgrounds, honest green/amber progress scoreboard, and interactive *"4 next questions — what results mean either way"* explorer. |
| [`intuitive_rope_demo.html`](./intuitive_rope_demo.html) | Quick intuition | Compact 4-button compass-arrow rope simulator demonstrating melting ripples vs. solid lumps, self-healing, and mutual attraction from one length-lock rule. |
| [`constraint_first_visual_lab.html`](./constraint_first_visual_lab.html) | Technical readers | 6-tab showcase embedding exact verified telemetry from Stages I–V, interactive 8-cell CA ring, diamond-graph `κ_𝒫` switcher, live 2-field RATTLE PDE simulator with `λ(x)` and `S¹` circle inset, Casimir vs. shadowing plots, and Propositions 13.1–13.4. |
| [`constraint_field_widget.html`](./constraint_field_widget.html) | Quick technical demo | Compact live 2-field RATTLE PDE widget evolving `(ψ₁, ψ₂)` directly in ℝ². |

## Local Preview

Open `web/index.html` directly in a modern browser, or serve locally:

```bash
python3 -m http.server 8000 --directory web
# Visit http://localhost:8000
```

## Hosting on GitHub Pages

1. Push the repository to GitHub.
2. Open **Settings → Pages**.
3. Under **Build and deployment**, select **Deploy from a branch** → branch `main`.
4. To serve the visual labs at the root URL, either select a GitHub Actions Pages workflow targeting `./web` or visit `https://<username>.github.io/constraint-first-theory/web/`.

> **Note:** The standalone pages load Tailwind CSS from `https://cdn.tailwindcss.com` for styling; all physics solvers, canvas animations, and embedded Stage I–V datasets run 100% locally in client-side JavaScript.
