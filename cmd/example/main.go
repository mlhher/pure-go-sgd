package main

import (
	"fmt"
	"math/rand"

	"github.com/mlhher/pure-go-sgd/pkg/neural"
	"gonum.org/v1/gonum/mat"
)

var rng = rand.New(rand.NewSource(42))

func main() {

	// 1. Define XOR Data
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

	// 2. Initialize Network
	// 2 Inputs -> 4 Hidden (Tanh) -> 1 Output (Sigmoid)
	// Note: Tanh is utilized here to minimize dead neuron risk in small architectures.
	net := neural.NewNetwork(2, []int{4, 1},
		neural.NewActivators([]neural.ActivationIdentifier{neural.TANH, neural.SIGMOID}),
		0.01, 0.0,
	)

	optimizer := neural.NewAdamOptimizer(0.01)
	optimizer.Initialize(net.GetLayers())

	fmt.Println("Training XOR using Adam...")

	// 3. Training Loop
	epochs := 2000
	for i := range epochs {
		// Calculate Gradients
		wGrads, bGrads := net.ComputeGradients(inputs, targets)

		// Apply Adam Update
		optimizer.Update(wGrads, bGrads, net)

		if i%500 == 0 {
			output := net.Predict(inputs, false)
			loss := neural.MSE(output, targets)
			fmt.Printf("Epoch %d: Loss = %.6f\n", i, loss)
		}
	}

	// 4. Evaluate
	fmt.Println("\nEvaluation:")
	output := net.Predict(inputs, false)

	for i := range 4 {
		in := inputs.RowView(i)
		out := output.At(i, 0)
		expected := targets.At(i, 0)
		fmt.Printf("Input: %.0f, %.0f -> Output: %.4f (Expected: %.0f)\n",
			in.AtVec(0), in.AtVec(1), out, expected)
	}
}
