package neural

import (
	"math"
	"math/rand"

	"gonum.org/v1/gonum/mat"
)

func glorotInitialization(inputUnits, outputUnits int) []float64 {
	weightMatrix := make([]float64, outputUnits*inputUnits)
	limit := math.Sqrt(6.0 / float64(inputUnits+outputUnits))

	for i := range weightMatrix {
		weightMatrix[i] = rand.Float64()*2*limit - limit
	}
	return weightMatrix
}

func newLayer(inputs, outputs int, activator Activator) *Layer {
	wA := glorotInitialization(inputs, outputs)
	bA := glorotInitialization(1, outputs)

	return &Layer{
		w:         mat.NewDense(inputs, outputs, wA),
		b:         mat.NewDense(1, outputs, bA),
		a:         new(mat.Dense),
		z:         new(mat.Dense),
		e:         new(mat.Dense),
		activator: activator,
	}
}

func NewNetwork(inputs int, layers []int, activations []Activator, learningRate float64, dropoutRate float64) *Network {
	if len(layers) != len(activations) {
		panic("layers and activations must have same length")
	}

	l := make([]*Layer, len(layers))
	for i := range layers {
		if i == 0 {
			l[i] = newLayer(inputs, layers[i], activations[i])
		} else {
			l[i] = newLayer(layers[i-1], layers[i], activations[i])
		}
	}

	return &Network{l, learningRate, dropoutRate}
}
