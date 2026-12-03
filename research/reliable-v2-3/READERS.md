# Nested native read directions

Let $r$ be the immutable retrieved value, $h$ the current reset residual, $q$ the frozen read confidence, and $z_0$ the inherited v2.1 residual. Four inherited directions encode $z_0-h$, confidence-scaled background and two frozen learned transformations. Their order and native initialization match v2.2 D. For width $K>4$, add the following direction for $p=1,\ldots,K-4$.

$$B_{4+p}=q\|h\|_2\,\mathrm{unit}(r)\odot s_p,\qquad (s_p)_i=(-1)^{\mathrm{popcount}(i\,\&\,p)}.$$

At width 2,048 these sign masks are balanced and orthogonal before elementwise modulation. Multiplication by the retrieved value can yield nonorthogonal or dependent columns. A learned 16-unit shared controller takes the retrieved value, current key, current context and read confidence, then predicts bounded coefficients. Both training conditions at a given width have the same parameter counts. The four-direction controller has 98,404 trainable parameters. Each extra direction adds 17 parameters. Zero memory gives zero extra displacement. The actual output is clipped to the registered displacement radius, then scored by Qwen’s original final normalization and vocabulary head.

The only persistent per-stream memory is the original packed ridge state. Controller weights are shared across streams. Active vocabulary cuts and target-aware solutions are confined to offline development. The read basis and coefficient bounds limit the meaning of observed failures. [Reader implementation](reader23.py) · [Geometry](MATH.md) · [Controller training](DEVELOPMENT.md)
