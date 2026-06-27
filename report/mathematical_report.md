# Mathematical Report — Gradient Descent in Linear Regression

**Week 2 | Prime Innovators AI Engineering Internship**
**Author:** Abdul Rehman Raja

---

## 1. What Is Gradient Descent Doing?

Linear regression finds weights **w** and bias **b** such that the prediction ŷ = **w**ᵀ**x** + b is as close to the true y as possible. "Close" is measured by the Mean Squared Error cost function:

$$J(\mathbf{w}, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2$$

For linear regression this surface is convex — shaped like a bowl with exactly one minimum. Gradient descent finds that minimum by repeatedly asking: *which direction is downhill from here?* The answer is the negative gradient.

At each iteration the weights update as:

$$\mathbf{w} \leftarrow \mathbf{w} - \alpha \cdot \frac{1}{m} \mathbf{X}^T(\hat{y} - y)$$
$$b \leftarrow b - \alpha \cdot \frac{1}{m} \sum_{i=1}^{m}(\hat{y}^{(i)} - y^{(i)})$$

The gradient points in the direction of steepest increase in cost. Subtracting it moves the weights toward lower cost. Repeat this enough times and the weights converge to the optimal values.

When I implemented this and watched the cost history print during training, the thing that surprised me was how fast the early iterations drop. The first 200 epochs on the student scores dataset took the cost from ~900 down to ~56. The next 800 epochs only brought it from 56 to 7.36. Most of the learning happens early when the gradient is large — exactly what the math predicts.

---

## 2. Why the Learning Rate Matters

The learning rate α is the one number that can make gradient descent work or completely break it. I tested three values on the same dataset to see this directly.

**α = 0.001 — too small**

The cost decreased but incredibly slowly. After 1000 iterations the final cost was still around 368 — essentially where a good model starts. The steps were so small that the algorithm was barely moving down the bowl. In practice this means you either wait much longer or never reach a good solution in a reasonable time.

**α = 0.01 — just right**

Cost dropped from 900 to 7.36 in 1000 iterations. The curve in `outputs/plots/cost_curve.png` shows a steep drop in the first 300 epochs that gradually flattens as the gradient shrinks near the minimum. The model reached R² = 0.966 on the test set. This is what healthy convergence looks like.

**α = 0.1 — too large**

This was the most instructive experiment. Instead of converging, the cost oscillated — the algorithm overshot the minimum, climbed the other side of the bowl, then overshot again in the opposite direction. The steps were so large that the algorithm was bouncing back and forth across the valley rather than settling into it. The learning rate comparison plot (`learning_rate_comparison.png`) shows this divergence clearly: while α = 0.01 gives a smooth decreasing curve, α = 0.1 is erratic and the cost never stabilizes.

The geometric intuition: imagine rolling a ball down a bowl. A tiny nudge barely moves it (α too small). A gentle push lets it roll smoothly to the bottom (α just right). Hitting it hard sends it flying up the other wall (α too large).

---

## 3. The Role of Feature Normalization

Before any of this worked correctly on the multivariate housing dataset (4 features: sqft, bedrooms, bathrooms, age), I had to apply Z-score normalization. Without it, the feature `sqft` has values in the range 600–4000 while `bedrooms` ranges from 1–5. This makes the cost surface highly elongated — the gradient points mostly in the direction of the large-scale feature and a single learning rate cannot work well for all weights simultaneously.

After normalization every feature has mean 0 and standard deviation 1. The cost surface becomes symmetric and α = 0.01 converges properly on all four weights at once.

---

## 4. Overfitting vs Underfitting

A model that fits training data too closely — memorizing noise rather than the true pattern — is **overfitting**. A model that is too simple is **underfitting**. For my implementation:

The residual plot (`outputs/plots/residuals.png`) shows errors distributed randomly around zero with no systematic pattern — if there were a curve in the residuals it would indicate the linear model is underfitting a non-linear relationship.

The train R² (0.9699) and test R² (0.9661) being nearly identical confirms the model generalized well. A large gap between the two would signal overfitting.

---

## 5. Summary

Implementing gradient descent by hand — computing gradients in NumPy, watching the cost print at each epoch, debugging the learning rate — gave me a much clearer picture of what libraries like PyTorch are doing internally. The math is straightforward once you see it running: compute the error, find which direction increases it, move the opposite way, repeat.
