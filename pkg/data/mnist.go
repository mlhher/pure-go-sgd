package data

import (
	"github.com/r2dtools/mnist/loader"
	"gonum.org/v1/gonum/mat"
)

// MNISTData holds prepared MNIST matrices
type MNISTData struct {
	TrainFeatures *mat.Dense
	TrainLabels   *mat.Dense
	TestFeatures  *mat.Dense
	TestLabels    *mat.Dense
	NumClasses    int
}

// LoadMNIST loads and returns the MNIST dataset as gonum matrices.
// dir can be empty to auto-download, or a path to existing .gz files.
// Features are normalized to [0,1]. Labels are one-hot encoded.
func LoadMNIST(dir string) (*MNISTData, error) {
	train, test, err := loader.LoadData(dir)
	if err != nil {
		return nil, err
	}

	numClasses := 10

	trainFeatures := imagesToMatrix(train.Images)
	trainLabels := labelsToOneHot(train.Labels, numClasses)
	testFeatures := imagesToMatrix(test.Images)
	testLabels := labelsToOneHot(test.Labels, numClasses)

	return &MNISTData{
		TrainFeatures: trainFeatures,
		TrainLabels:   trainLabels,
		TestFeatures:  testFeatures,
		TestLabels:    testLabels,
		NumClasses:    numClasses,
	}, nil
}

func imagesToMatrix(images []loader.Image) *mat.Dense {
	n := len(images)
	pixels := len(images[0])

	featData := make([]float64, n*pixels)
	for i := range n {
		off := i * pixels
		for j := range pixels {
			featData[off+j] = float64(images[i][j]) / 255.0
		}
	}

	return mat.NewDense(n, pixels, featData)
}

func labelsToOneHot(labels []loader.Label, numClasses int) *mat.Dense {
	n := len(labels)
	labelData := make([]float64, n*numClasses)
	for i := range n {
		labelData[i*numClasses+int(labels[i])] = 1.0
	}
	return mat.NewDense(n, numClasses, labelData)
}
