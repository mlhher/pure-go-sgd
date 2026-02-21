package data

import (
	"image"
	"image/color"
	"image/png"
	"math/rand"
	"os"

	"gonum.org/v1/gonum/mat"
)

// SubMatrix extracts a slice of rows from a matrix.
func SubMatrix(m *mat.Dense, startBlock, endBlock int) *mat.Dense {
	rows, cols := m.Dims()
	if startBlock < 0 {
		startBlock = 0
	}
	if endBlock > rows {
		endBlock = rows
	}
	// Slice the matrix
	return m.Slice(startBlock, endBlock, 0, cols).(*mat.Dense)
}

// Perturb adds small random noise to the matrix.
func Perturb(m *mat.Dense) *mat.Dense {
	r, c := m.Dims()
	out := mat.NewDense(r, c, nil)
	out.Apply(func(i, j int, v float64) float64 {
		noise := (rand.Float64() - 0.5) * 0.01 // +/- 0.005
		return v + noise
	}, m)
	return out
}

// ShuffleBatch returns a random batch from features and results.
// If pertubate is true, adds noise to features.
func ShuffleBatch(features *mat.Dense, results *mat.Dense, batchSize int, pertubateFlag bool) (*mat.Dense, *mat.Dense) {
	rows := features.RawMatrix().Rows
	if rows <= batchSize {
		return features, results
	}
	startIdx := rand.Intn(rows - batchSize)
	endIdx := startIdx + batchSize

	subFeatures := SubMatrix(features, startIdx, endIdx)
	subResults := SubMatrix(results, startIdx, endIdx)

	if pertubateFlag {
		subFeatures = Perturb(subFeatures)
	}
	return subFeatures, subResults
}

// SaveFloatSliceAsImage saves a raw float slice (0-1) as a grayscale PNG image.
func SaveFloatSliceAsImage(data []float64, width, height int, filename string) error {
	img := image.NewGray(image.Rect(0, 0, width, height))

	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			val := data[y*width+x]
			grayVal := uint8(val * 255)
			img.SetGray(x, y, color.Gray{Y: grayVal})
		}
	}

	file, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer file.Close()

	return png.Encode(file, img)
}
