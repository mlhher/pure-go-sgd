package neural

import (
	"fmt"
	"math"
	"testing"

	"github.com/mlhher/pure-go-sgd/pkg/data"
	"gonum.org/v1/gonum/mat"
)

// TestMNISTClassification trains a simple MLP on MNIST and checks accuracy.
func TestMNISTClassification(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping MNIST test in short mode")
	}

	// load data from datasets/mnist/
	mnist, err := data.LoadMNIST("../../datasets/mnist/")
	if err != nil {
		t.Fatalf("failed to load MNIST: %v", err)
	}

	// 784 -> 64 -> 64 -> 10 (softmax)
	net := NewNetwork(784, []int{64, 64, mnist.NumClasses},
		NewActivators([]ActivationIdentifier{RELU, RELU, SOFTMAX}),
		0.001, 0.0,
	)

	optimizer := NewAdamOptimizer(0.001)
	optimizer.Initialize(net.GetLayers())

	epochs := 20
	batchSize := 64
	trainRows := mnist.TrainFeatures.RawMatrix().Rows

	for epoch := range epochs {
		for offset := 0; offset+batchSize <= trainRows; offset += batchSize {
			batchFeatures := data.SubMatrix(mnist.TrainFeatures, offset, offset+batchSize)
			batchLabels := data.SubMatrix(mnist.TrainLabels, offset, offset+batchSize)

			wGrads, bGrads := net.ComputeGradients(batchFeatures, batchLabels)
			optimizer.Update(wGrads, bGrads, net)
		}

		pred := net.Predict(mnist.TestFeatures, false)
		acc := CrossEntropyAccuracy(pred, mnist.TestLabels)
		fmt.Printf("Epoch %d: Accuracy = %.2f%%\n", epoch, acc*100)
	}

	// final accuracy
	pred := net.Predict(mnist.TestFeatures, false)
	acc := CrossEntropyAccuracy(pred, mnist.TestLabels)
	fmt.Printf("Final Accuracy: %.2f%%\n", acc*100)

	if acc < 0.90 {
		t.Errorf("MNIST accuracy too low: %.2f%% (expected > 90%%)", acc*100)
	}
}

// TestMNISTAutoencoder trains an autoencoder on MNIST and checks reconstruction loss.
func TestMNISTAutoencoder(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping MNIST autoencoder test in short mode")
	}

	mnist, err := data.LoadMNIST("../../datasets/mnist/")
	if err != nil {
		t.Fatalf("failed to load MNIST: %v", err)
	}

	// autoencoder: 784 -> 256 -> 128 -> 32 -> 128 -> 256 -> 784
	activations := []ActivationIdentifier{RELU, RELU, RELU, RELU, RELU, SIGMOID}
	net := NewNetwork(784, []int{256, 128, 32, 128, 256, 784},
		NewActivators(activations), 0.1, 0.0,
	)

	optimizer := NewAdamOptimizer(0.001)
	optimizer.Initialize(net.GetLayers())

	// train on a subset for speed
	trainSize := 5000
	trainFeatures := data.SubMatrix(mnist.TrainFeatures, 0, trainSize)

	epochs := 20
	batchSize := 64

	var lastLoss float64
	for epoch := range epochs {
		for offset := 0; offset+batchSize <= trainSize; offset += batchSize {
			batch := data.SubMatrix(trainFeatures, offset, offset+batchSize)
			// autoencoder: input == target
			wGrads, bGrads := net.ComputeGradients(batch, batch)
			optimizer.Update(wGrads, bGrads, net)
		}

		// MSE on a test subset
		testSub := data.SubMatrix(mnist.TestFeatures, 0, 500)
		pred := net.Predict(testSub, false)
		lastLoss = mse(pred, testSub)
		fmt.Printf("Epoch %d: Reconstruction MSE = %.6f\n", epoch, lastLoss)

		if epoch%5 == 0 || epoch == epochs-1 {
			// Save the first image from testSub and its reconstruction
			orig := testSub.RawRowView(0)
			reconst := pred.RawRowView(0)
			data.SaveFloatSliceAsImage(orig, 28, 28, fmt.Sprintf("original_epoch%d.png", epoch))
			data.SaveFloatSliceAsImage(reconst, 28, 28, fmt.Sprintf("reconstructed_epoch%d.png", epoch))
		}
	}

	// after 20 epochs, reconstruction loss should be reasonable
	if lastLoss > 0.05 {
		t.Errorf("autoencoder reconstruction loss too high: %.6f (expected < 0.05)", lastLoss)
	}
}

// mse computes mean squared error between two matrices
func mse(predicted, expected *mat.Dense) float64 {
	rows, cols := predicted.Dims()
	total := 0.0
	for i := range rows {
		for j := range cols {
			d := predicted.At(i, j) - expected.At(i, j)
			total += d * d
		}
	}
	return total / float64(rows*cols)
}

// regression returns total absolute error (L1)
func regression(predicted, expected *mat.Dense) float64 {
	rows, cols := predicted.Dims()
	total := 0.0
	for i := range rows {
		for j := range cols {
			total += math.Abs(predicted.At(i, j) - expected.At(i, j))
		}
	}
	return total
}
