package neural

import (
	"testing"

	"gonum.org/v1/gonum/mat"
)

// BenchmarkPredict_Small benchmarks forward pass on a small network (2->4->1)
func BenchmarkPredict_Small(b *testing.B) {
	net := NewNetwork(2, []int{4, 1},
		NewActivators([]ActivationIdentifier{TANH, SIGMOID}),
		0.01, 0.0,
	)
	inputs := mat.NewDense(1, 2, []float64{1, 0})

	b.ResetTimer()
	for range b.N {
		net.Predict(inputs, false)
	}
}

// BenchmarkPredict_Medium benchmarks forward pass on a medium network (784->128->64->10)
func BenchmarkPredict_Medium(b *testing.B) {
	net := NewNetwork(784, []int{128, 64, 10},
		NewActivators([]ActivationIdentifier{RELU, RELU, SOFTMAX}),
		0.001, 0.0,
	)
	// single sample, 784 features
	input := make([]float64, 784)
	for i := range input {
		input[i] = 0.5
	}
	inputs := mat.NewDense(1, 784, input)

	b.ResetTimer()
	for range b.N {
		net.Predict(inputs, false)
	}
}

// BenchmarkBackprop_Small benchmarks gradient computation on a small network
func BenchmarkBackprop_Small(b *testing.B) {
	net := NewNetwork(2, []int{4, 1},
		NewActivators([]ActivationIdentifier{TANH, SIGMOID}),
		0.01, 0.0,
	)
	inputs := mat.NewDense(4, 2, []float64{0, 0, 0, 1, 1, 0, 1, 1})
	targets := mat.NewDense(4, 1, []float64{0, 1, 1, 0})

	b.ResetTimer()
	for range b.N {
		net.ComputeGradients(inputs, targets)
	}
}
