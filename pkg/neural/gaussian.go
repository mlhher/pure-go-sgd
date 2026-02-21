package neural

import (
	"math"
	"math/rand"
)

// AddGaussianNoise adds Gaussian noise with standard deviation sigma to a 2D float64 slice
func AddGaussianNoise1D(data []float64, sigma float64) []float64 {
	noisy := make([]float64, len(data))
	for i := range noisy {
		noise := gaussianRandom(0, sigma)
		noisy[i] = data[i] + noise
	}

	return noisy
}

// AddGaussianNoise adds Gaussian noise with standard deviation sigma to a 2D float64 slice
func AddGaussianNoise2D(data [][]float64, sigma float64) [][]float64 {
	rows := len(data)
	if rows == 0 {
		return data
	}
	cols := len(data[0])

	// Create a new slice to store the noisy data
	noisy := make([][]float64, rows)
	for i := range noisy {
		noisy[i] = make([]float64, cols)
		for j := range noisy[i] {
			// Generate Gaussian noise using Box-Muller transform
			noise := gaussianRandom(0, sigma)
			noisy[i][j] = data[i][j] + noise
		}
	}

	return noisy
}

// gaussianRandom generates a random number from a Gaussian distribution
// using the Box-Muller transform
func gaussianRandom(mean, sigma float64) float64 {
	u1 := rand.Float64()
	u2 := rand.Float64()

	// Box-Muller transform
	z0 := math.Sqrt(-2*math.Log(u1)) * math.Cos(2*math.Pi*u2)

	return mean + z0*sigma
}
