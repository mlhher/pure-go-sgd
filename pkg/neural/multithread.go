package neural

import (
	"math/rand"
	"sync"

	"github.com/mlhher/pure-go-sgd/pkg/data"
	"gonum.org/v1/gonum/mat"
)

// ComputeGradients computes the gradients for the given batch.
// This allows external optimizers (like Adam) to apply updates.
func (network *Network) ComputeGradients(features, results *mat.Dense) ([]*mat.Dense, []*mat.Dense) {
	z, a, masks := network.PredictAsync(features, true)
	return network.backprop_async(a, z, masks, features, results)
}

func (network *Network) Train(features *mat.Dense, results *mat.Dense, batchSize, threads int) {
	waitG := sync.WaitGroup{}
	var mu sync.Mutex

	wGrads := make([]*mat.Dense, len(network.layers))
	bGrads := make([]*mat.Dense, len(network.layers))
	for i := range network.layers {
		wGradRows, wGradCols := network.layers[i].w.Dims()
		_, bGradCols := network.layers[i].b.Dims()
		wGrads[i] = mat.NewDense(wGradRows, wGradCols, nil)
		bGrads[i] = mat.NewDense(1, bGradCols, nil)
	}

	for range threads {
		waitG.Add(1)
		go func() {
			defer waitG.Done()
			subFeatures, subResults := data.ShuffleBatch(features, results, batchSize, false)
			z, a, masks := network.PredictAsync(subFeatures, true)
			wg, bg := network.backprop_async(a, z, masks, subFeatures, subResults)

			mu.Lock()
			for j := 0; j < len(wg); j++ {
				wGrads[j].Add(wGrads[j], wg[j])
				bGrads[j].Add(bGrads[j], bg[j])
			}
			mu.Unlock()
		}()
	}
	waitG.Wait()

	// Average gradients and apply learning rate
	//totalSamples := float64(threads * batchSize)
	//scaleFactor := network.learningRate / totalSamples
	scaleFactor := network.learningRate / float64(threads)

	for i := range wGrads {
		wGrads[i].Scale(scaleFactor, wGrads[i])
		bGrads[i].Scale(scaleFactor, bGrads[i])
		network.layers[i].w.Sub(network.layers[i].w, wGrads[i])
		network.layers[i].b.Sub(network.layers[i].b, bGrads[i])
	}
}

// TrainBatch trains directly on the provided batch without resampling.
// This is useful when the caller has already prepared the batch.
func (network *Network) TrainBatch(features *mat.Dense, results *mat.Dense, learningRate float64) {
	// Forward pass
	z, a, masks := network.PredictAsync(features, true)

	// Backward pass
	wGrads, bGrads := network.backprop_async(a, z, masks, features, results)

	// Apply gradients
	for i := range wGrads {
		wGrads[i].Scale(learningRate, wGrads[i])
		bGrads[i].Scale(learningRate, bGrads[i])
		network.layers[i].w.Sub(network.layers[i].w, wGrads[i])
		network.layers[i].b.Sub(network.layers[i].b, bGrads[i])
	}
}

// TrainBatchWeighted trains with per-sample weights applied to gradients.
// sampleWeights: weight for each sample (row) in the batch
// CalculateGradientsWeighted computes gradients for a weighted batch but DOES NOT update weights.
// Returns wGrads, bGrads for accumulation.
func (network *Network) CalculateGradientsWeighted(features, results *mat.Dense, sampleWeights []float64) ([]*mat.Dense, []*mat.Dense) {
	// Forward pass
	z, a, masks := network.PredictAsync(features, true)

	// Scale the output error by sample weights before backprop
	rows, cols := results.Dims()
	scaledResults := mat.NewDense(rows, cols, nil)
	scaledPredicted := mat.NewDense(rows, cols, nil)

	for i := range rows {
		w := 1.0
		if sampleWeights != nil && i < len(sampleWeights) {
			w = sampleWeights[i]
		}
		// Scale both prediction and target by sqrt(w) so error gets scaled by w
		sqrtW := 1.0
		if w > 0 {
			sqrtW = w // Actually just scale the whole row
		}
		for j := range cols {
			scaledResults.Set(i, j, results.At(i, j)*sqrtW)
			scaledPredicted.Set(i, j, a[len(a)-1].At(i, j)*sqrtW)
		}
	}

	// Replace last activation with scaled version
	a[len(a)-1] = scaledPredicted

	// Backward pass with weighted error
	return network.backprop_async(a, z, masks, features, scaledResults)
}

// TrainBatchWeighted trains with per-sample weights applied to gradients.
// sampleWeights: weight for each sample (row) in the batch
func (network *Network) TrainBatchWeighted(features, results *mat.Dense, learningRate float64, sampleWeights []float64) {
	wGrads, bGrads := network.CalculateGradientsWeighted(features, results, sampleWeights)

	// Apply gradients
	for i := range wGrads {
		wGrads[i].Scale(learningRate, wGrads[i])
		bGrads[i].Scale(learningRate, bGrads[i])
		network.layers[i].w.Sub(network.layers[i].w, wGrads[i])
		network.layers[i].b.Sub(network.layers[i].b, bGrads[i])
	}
}

// fn() must return the prepared inputs and outputs.
// There will not be any further processing.
func (network *Network) TrainAdam(fn func() (*mat.Dense, *mat.Dense), batchSize, threads int, optimizer *AdamOptimizer) {
	waitG := sync.WaitGroup{}

	// Initialize gradient accumulators
	var mu sync.Mutex
	wGrads := make([]*mat.Dense, len(network.layers))
	bGrads := make([]*mat.Dense, len(network.layers))
	for i := range network.layers {
		wGradRows, wGradCols := network.layers[i].w.Dims()
		_, bGradCols := network.layers[i].b.Dims()
		wGrads[i] = mat.NewDense(wGradRows, wGradCols, nil)
		bGrads[i] = mat.NewDense(1, bGradCols, nil)
	}

	for range threads {
		waitG.Add(1)

		go func() {
			subFeatures, subResults := fn()

			// inject gaussian noise
			if rand.Float32() < 0.5 {
				raw := subFeatures.RawMatrix().Data
				subFeatures = mat.NewDense(subFeatures.RawMatrix().Rows, subFeatures.RawMatrix().Cols, AddGaussianNoise1D(raw, 0.1)) // TODO: Sigma, uniform
			}

			// Compute gradients for this batch
			z, a, _ := network.PredictAsync(subFeatures, true)
			wg, bg := network.backprop_async(a, z, nil, subFeatures, subResults)

			// Accumulate gradients into wGrads and bGrads
			mu.Lock()
			for j := range wg {
				wGrads[j].Add(wg[j], wGrads[j])
				bGrads[j].Add(bg[j], bGrads[j])
			}
			mu.Unlock()
			waitG.Done()
		}()
	}

	waitG.Wait()

	// Average gradients across threads
	totalSamples := float64(threads * batchSize)
	for i := range wGrads {
		wGrads[i].Scale(1.0/totalSamples, wGrads[i])
		bGrads[i].Scale(1.0/totalSamples, bGrads[i])
	}

	// Apply Adam update
	optimizer.Update(wGrads, bGrads, network)
}
