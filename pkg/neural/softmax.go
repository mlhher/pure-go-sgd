package neural

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

// CrossEntropyLoss calculates the cross-entropy loss for softmax outputs
// y: true labels (one-hot encoded), yHat: predicted probabilities from softmax
func CrossEntropyLoss(y, yHat *mat.Dense) float64 {
	r, c := y.Dims()
	sum := 0.0

	for i := range r {
		for j := range c {
			trueVal := y.At(i, j)
			predVal := yHat.At(i, j)
			// Avoid log(0) by adding small epsilon
			if trueVal > 0 && predVal > 0 {
				predVal = math.Max(predVal, 1e-15)
				sum -= trueVal * math.Log(predVal)
			}
		}
	}

	return sum / float64(r)
}

// SoftmaxCrossEntropyGradient calculates the gradient of cross-entropy loss w.r.t. weights
// X: input features, y: true labels (one-hot encoded), yHat: softmax outputs,
// returns gradient of loss w.r.t weights
func SoftmaxCrossEntropyGradient(X, y, yHat *mat.Dense) *mat.Dense {
	// Calculate error: yHat - y
	error := mat.NewDense(0, 0, nil)
	error.CloneFrom(yHat)
	error.Sub(error, y)

	// Gradient = X^T * (yHat - y)
	// For multiple examples, X is m×n where m is number of examples
	XT := X.T()
	gradient := mat.NewDense(0, 0, nil)
	gradient.Mul(XT, error)

	return gradient
}

// Softmax applies the softmax function to each row of the input matrix
func Softmax(z *mat.Dense) *mat.Dense {
	rows, cols := z.Dims()
	result := mat.NewDense(rows, cols, nil)

	// Apply softmax row by row
	for i := range rows {
		// Find max value in row for numerical stability
		max := math.Inf(-1)
		for j := range cols {
			if z.At(i, j) > max {
				max = z.At(i, j)
			}
		}

		// Calculate softmax denominator
		sum := 0.0
		for j := range cols {
			sum += math.Exp(z.At(i, j) - max)
		}

		// Set softmax values
		for j := range cols {
			result.Set(i, j, math.Exp(z.At(i, j)-max)/sum)
		}
	}

	return result
}
