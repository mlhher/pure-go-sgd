package neural

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

// AdamOptimizer implements the Adam optimization algorithm for neural network training
type AdamOptimizer struct {
	learningRate float64
	beta1        float64
	beta2        float64
	epsilon      float64

	// Per-parameter state (first and second moments)
	momentum []*mat.Dense // First moment (mean)
	velocity []*mat.Dense // Second moment (uncentered variance)
	timeStep int
}

// NewAdamOptimizer creates a new Adam optimizer with default parameters
func NewAdamOptimizer(learningRate float64) *AdamOptimizer {
	return &AdamOptimizer{
		learningRate: learningRate,
		beta1:        0.9,
		beta2:        0.999,
		epsilon:      1e-8,
		timeStep:     0,
	}
}

// Initialize sets up the optimizer state for a network with given weights and biases
func (ao *AdamOptimizer) Initialize(layers []*Layer) {
	ao.momentum = make([]*mat.Dense, len(layers)*2)
	ao.velocity = make([]*mat.Dense, len(layers)*2)

	for i, layer := range layers {
		rows, cols := layer.w.Dims()
		ao.momentum[i] = mat.NewDense(rows, cols, nil)
		ao.velocity[i] = mat.NewDense(rows, cols, nil)

		_, biasCols := layer.b.Dims()
		ao.momentum[len(layers)+i] = mat.NewDense(1, biasCols, nil)
		ao.velocity[len(layers)+i] = mat.NewDense(1, biasCols, nil)
	}
}

// Update applies Adam optimization to update network parameters
// wGradients and bGradients are the computed gradients from backpropagation
func (ao *AdamOptimizer) Update(wGradients, bGradients []*mat.Dense, network *Network) {
	ao.timeStep++

	// Bias correction factors
	beta1Power := math.Pow(ao.beta1, float64(ao.timeStep))
	beta2Power := math.Pow(ao.beta2, float64(ao.timeStep))

	mhat := 1.0 / (1.0 - beta1Power)
	vhat := 1.0 / (1.0 - beta2Power)

	// Update momentum and velocity for weights and biases
	for i := range network.layers {
		// Update weight moments
		ao.momentum[i] = updateFirstMoment(ao.momentum[i], wGradients[i], ao.beta1)
		ao.velocity[i] = updateSecondMoment(ao.velocity[i], wGradients[i], ao.beta2)

		// Update bias moments
		ao.momentum[len(network.layers)+i] = updateFirstMoment(ao.momentum[len(network.layers)+i], bGradients[i], ao.beta1)
		ao.velocity[len(network.layers)+i] = updateSecondMoment(ao.velocity[len(network.layers)+i], bGradients[i], ao.beta2)

		// Update parameters using corrected moments
		ao.updateParameters(network.layers[i].w, network.layers[i].b, ao.momentum[i], ao.momentum[len(network.layers)+i], ao.velocity[i], ao.velocity[len(network.layers)+i], mhat, vhat)
	}
}

// m_t = ß1*m_{t-1} + (1-ß1)*g_t
func updateFirstMoment(currentMoment, gradient *mat.Dense, beta1 float64) *mat.Dense {
	g_r, g_c := gradient.Dims()
	newMoment := mat.NewDense(g_r, g_c, nil)
	newMoment.Scale(beta1, currentMoment)
	added := mat.NewDense(g_r, g_c, nil)
	added.Scale(1.0-beta1, gradient)
	newMoment.Add(newMoment, added)
	return newMoment
}

// v_t = ß2*v_{t-1} + (1-ß2)*g_t^2
func updateSecondMoment(currentMoment, gradient *mat.Dense, beta2 float64) *mat.Dense {
	g_r, g_c := gradient.Dims()
	newVelocity := mat.NewDense(g_r, g_c, nil)
	newVelocity.Scale(beta2, currentMoment)

	gSquared := mat.NewDense(g_r, g_c, nil)
	gSquared.Apply(func(i, j int, v float64) float64 {
		return v * v
	}, gradient)

	scaledSquared := mat.NewDense(g_r, g_c, nil)
	scaledSquared.Scale(1.0-beta2, gSquared)
	newVelocity.Add(newVelocity, scaledSquared)

	return newVelocity
}

// theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + eps)
func (ao *AdamOptimizer) updateParameters(w, b, mW, mB, vW, vB *mat.Dense, mhat, vhat float64) {
	// Create copies of moments for corrected calculations to avoid modifying stored values
	r, c := mW.Dims()
	mW_corr := mat.NewDense(r, c, nil)
	r, c = mB.Dims()
	mB_corr := mat.NewDense(r, c, nil)
	r, c = vW.Dims()
	vW_corr := mat.NewDense(r, c, nil)
	r, c = vB.Dims()
	vB_corr := mat.NewDense(r, c, nil)

	// bias-corrected moments: m_hat = m_t/(1-ß1^t), v_hat = v_t/(1-ß2^t)
	mW_corr.Scale(mhat, mW)
	mB_corr.Scale(mhat, mB)
	vW_corr.Scale(vhat, vW)
	vB_corr.Scale(vhat, vB)

	// sqrt(v_hat) + eps
	vW_corr.Apply(func(i, j int, v float64) float64 {
		return math.Sqrt(v) + ao.epsilon
	}, vW_corr)
	vB_corr.Apply(func(i, j int, v float64) float64 {
		return math.Sqrt(v) + ao.epsilon
	}, vB_corr)

	// lr * m_hat / (sqrt(v_hat) + eps)
	mW_r, mW_c := mW.Dims()
	updateW := mat.NewDense(mW_r, mW_c, nil)
	updateW.DivElem(mW_corr, vW_corr)
	updateW.Scale(ao.learningRate, updateW)

	mB_r, mB_c := mB.Dims()
	updateB := mat.NewDense(mB_r, mB_c, nil)
	updateB.DivElem(mB_corr, vB_corr)
	updateB.Scale(ao.learningRate, updateB)

	// theta_t = theta_{t-1} - update
	w.Sub(w, updateW)
	b.Sub(b, updateB)
}
