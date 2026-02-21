package neural

import (
	"math"

	"gonum.org/v1/gonum/mat"
)

// WeightedCrossEntropyLoss computes the weighted cross-entropy loss for classification.
// predicted: softmax output (rows=samples, cols=classes)
// target: one-hot encoded targets (rows=samples, cols=classes)
// weights: per-class weights for handling imbalanced data (nil = uniform)
// Returns average loss over all samples.
func WeightedCrossEntropyLoss(predicted, target *mat.Dense, weights []float64) float64 {
	rows, cols := predicted.Dims()
	eps := 1e-15 // Avoid log(0)

	total := 0.0
	for i := range rows {
		for j := range cols {
			t := target.At(i, j)
			if t > 0 { // Only non-zero targets contribute
				p := predicted.At(i, j)
				if p < eps {
					p = eps
				}
				w := 1.0
				if weights != nil && j < len(weights) {
					w = weights[j]
				}
				total -= w * t * math.Log(p)
			}
		}
	}

	return total / float64(rows)
}

// CrossEntropyAccuracy computes classification accuracy
// predicted: softmax output (rows=samples, cols=classes)
// target: one-hot encoded targets (rows=samples, cols=classes)
// Returns fraction of correct predictions [0, 1]
func CrossEntropyAccuracy(predicted, target *mat.Dense) float64 {
	rows, cols := predicted.Dims()
	correct := 0

	for i := range rows {
		// Find predicted class (argmax)
		predClass := 0
		predMax := predicted.At(i, 0)
		for j := range cols {
			if predicted.At(i, j) > predMax {
				predMax = predicted.At(i, j)
				predClass = j
			}
		}

		// Find target class (argmax of one-hot)
		targetClass := 0
		targetMax := target.At(i, 0)
		for j := range cols {
			if target.At(i, j) > targetMax {
				targetMax = target.At(i, j)
				targetClass = j
			}
		}

		if predClass == targetClass {
			correct++
		}
	}

	return float64(correct) / float64(rows)
}

// NewMLP creates a simple multi-layer perceptron with ReLU hidden layers and Softmax output.
// Example: NewMLP(14, []int{32, 16, 3}, 0.001, 0.2)
func NewMLP(inputSize int, layerSizes []int, learningRate float64, dropoutRate float64) *Network {
	if len(layerSizes) < 1 {
		panic("need at least one layer (output)")
	}

	activations := make([]Activator, len(layerSizes))
	for i := range len(layerSizes) - 1 {
		activations[i] = &Relu{} // Hidden layers: ReLU
	}
	activations[len(layerSizes)-1] = &SoftmaxProxy{} // Output: Softmax

	return NewNetwork(inputSize, layerSizes, activations, learningRate, dropoutRate)
}

// ToOneHot converts integer labels to one-hot encoded matrix
func ToOneHot(labels []int, numClasses int) *mat.Dense {
	oneHot := mat.NewDense(len(labels), numClasses, nil)
	for i, label := range labels {
		if label >= 0 && label < numClasses {
			oneHot.Set(i, label, 1.0)
		}
	}
	return oneHot
}

// FromOneHot converts one-hot encoded matrix back to integer labels
func FromOneHot(oneHot *mat.Dense) []int {
	rows, cols := oneHot.Dims()
	labels := make([]int, rows)

	for i := range rows {
		maxIdx := 0
		maxVal := oneHot.At(i, 0)
		for j := range cols {
			if oneHot.At(i, j) > maxVal {
				maxVal = oneHot.At(i, j)
				maxIdx = j
			}
		}
		labels[i] = maxIdx
	}

	return labels
}
