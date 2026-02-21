package neural

import (
	"testing"

	"gonum.org/v1/gonum/mat"
)

func TestAdamOptimizer_XOR(t *testing.T) {
	inputs := mat.NewDense(4, 2, []float64{
		0, 0,
		0, 1,
		1, 0,
		1, 1,
	})
	targets := mat.NewDense(4, 1, []float64{
		0,
		1,
		1,
		0,
	})

	// Network: 2 -> 4 -> 1
	// Using Tanh for hidden to avoid dead Relu/Init issues in small test
	net := NewNetwork(2, []int{4, 1}, NewActivators([]ActivationIdentifier{TANH, SIGMOID}), 0.01, 0.0)

	optimizer := NewAdamOptimizer(0.01)
	optimizer.Initialize(net.layers)

	// Train
	epochs := 2000
	for i := 0; i < epochs; i++ {
		z, a, masks := net.PredictAsync(inputs, true)
		wG, bG := net.backprop_async(a, z, masks, inputs, targets)

		optimizer.Update(wG, bG, net)
	}

	// Verify
	output := net.Predict(inputs, false)

	// Check inputs
	check := func(row int, expected float64) {
		got := output.At(row, 0)
		if expected == 0 && got > 0.2 {
			t.Errorf("Row %d: Expected 0, got %.4f", row, got)
		}
		if expected == 1 && got < 0.8 {
			t.Errorf("Row %d: Expected 1, got %.4f", row, got)
		}
	}

	check(0, 0)
	check(1, 1)
	check(2, 1)
	check(3, 0)
}
