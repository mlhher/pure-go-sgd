package neural

import (
	"math/rand"

	"gonum.org/v1/gonum/mat"
)

type Layer struct {
	w *mat.Dense
	b *mat.Dense

	a *mat.Dense // activation = f(z)
	z *mat.Dense // weighted input = SUM(w*x)+b
	e *mat.Dense // delta/error = ((w_L+1)^T * e_L+1) * f'(zL)

	activator Activator
}

type Network struct {
	layers       []*Layer
	learningRate float64
	dropoutRate  float64
}

func costDerivative(predicted, expected *mat.Dense) *mat.Dense {
	// dC/da = predicted-expected
	r := new(mat.Dense)
	r.Sub(predicted, expected)
	return r
}

func (l *Layer) activate(x *mat.Dense) {
	// z = x * w + b
	// a = f(z)
	l.z = new(mat.Dense)
	l.a = new(mat.Dense)
	// l.z.Mul(x, l.w)
	l.z = MatMul(false, false, x, l.w, false)
	l.z.Apply(func(i, j int, v float64) float64 {
		return v + l.b.At(0, j)
	}, l.z)

	if l.activator.Identifier() == SOFTMAX {
		l.a = Softmax(l.z)
	} else {
		l.a.Apply(func(_, _ int, v float64) float64 {
			return l.activator.Activate(v)
		}, l.z)
	}
}

func (nn *Network) Predict(inputs *mat.Dense, training bool) *mat.Dense {
	last := inputs

	for i, layer := range nn.layers {
		layer.activate(last)

		// Apply Dropout if training and not output layer
		if training && nn.dropoutRate > 0 && i < len(nn.layers)-1 {
			nn.applyDropout(layer.a)
		}

		last = layer.a
	}

	return last
}

func (nn *Network) GetLayers() []*Layer {
	return nn.layers
}

func (n *Network) applyDropout(activations *mat.Dense) {
	r, c := activations.Dims()
	for i := range r {
		for j := range c {
			if rand.Float64() < n.dropoutRate {
				activations.Set(i, j, 0.0)
			} else {
				// Scale up to maintain expected value
				val := activations.At(i, j)
				activations.Set(i, j, val/(1.0-n.dropoutRate))
			}
		}
	}
}

// Cost function
func MSE(predicted, expected *mat.Dense) float64 {
	diff := new(mat.Dense)
	diff.Sub(predicted, expected)

	sum := 0.0
	r, c := diff.Dims()
	for i := range r {
		for j := range c {
			val := diff.At(i, j)
			sum += val * val
		}
	}
	return sum / (2.0 * float64(r*c))
}

func (nn *Network) backprop_async(as, zs, masks []*mat.Dense, inputs, expected *mat.Dense) (wg, bg []*mat.Dense) {
	useSoftmax := nn.layers[len(nn.layers)-1].activator.Identifier() == SOFTMAX
	//C := cost(predicted, expected)
	// dC/da_L
	dCda := costDerivative(as[len(as)-1], expected)
	// da_L/dz_L
	// NOTE: If the output layer uses Softmax
	// and categorical loss then the gradient
	// itself is (predicted-expected)
	dadz := mat.DenseCopyOf(zs[len(zs)-1])
	// If output layer is softmax fill matrix with ones.
	// nn.layers[len(nn.layers)-1].deriveAsync(zs[len(zs)-1])
	if useSoftmax {
		dadz.Apply(func(i, j int, v float64) float64 {
			return 1.
		}, dadz)
	} else {
		dadz = nn.layers[len(nn.layers)-1].deriveAsync(zs[len(zs)-1])
	}
	// nabla aL C
	deltas := make([]*mat.Dense, len(nn.layers))
	deltas[len(nn.layers)-1] = new(mat.Dense)
	deltas[len(nn.layers)-1].MulElem(dCda, dadz)

	for i := len(nn.layers) - 2; i > -1; i-- {
		// e_L = ((w_L+1)^T * e_L+1) * f'(zL)
		// daL/dzL
		deltas[i] = new(mat.Dense)
		deltas[i].Mul(deltas[i+1], nn.layers[i+1].w.T())

		// apply dropout mask
		if masks[i] != nil {
			deltas[i].MulElem(deltas[i], masks[i])
		}

		deltas[i].MulElem(deltas[i], nn.layers[i].deriveAsync(zs[i]))
	}

	// gradients
	// first layer
	wGradients := make([]*mat.Dense, 0)
	bGradients := make([]*mat.Dense, 0)

	wL := new(mat.Dense)
	bL := sumCols(deltas[0])
	wL.Mul(inputs.T(), deltas[0])
	wGradients = append(wGradients, wL)
	bGradients = append(bGradients, bL)

	// rest layers
	for i := 1; i < len(nn.layers); i++ {
		wL = new(mat.Dense)
		bL = sumCols(deltas[i])
		wL.Mul(as[i-1].T(), deltas[i])
		wGradients = append(wGradients, wL)
		bGradients = append(bGradients, bL)
	}

	// scale
	scaleFactor := 1.0 / float64(inputs.RawMatrix().Rows)
	for i := 0; i < len(wGradients); i++ {
		wGradients[i].Scale(scaleFactor, wGradients[i])
		bGradients[i].Scale(scaleFactor, bGradients[i])
	}

	return wGradients, bGradients
}

func (l *Layer) deriveAsync(z *mat.Dense) *mat.Dense {
	r := new(mat.Dense)
	r.Apply(func(i, j int, v float64) float64 {
		return l.activator.Derive(v)
	}, z)
	return r
}

func (nn *Network) PredictAsync(inputs *mat.Dense, training bool) (z, a, dropoutMasks []*mat.Dense) {
	last := inputs
	z = make([]*mat.Dense, 0)
	a = make([]*mat.Dense, 0)
	masks := make([]*mat.Dense, 0)

	for l, layer := range nn.layers {
		cz, ca := layer.activateAsync(last)
		// dropout
		binaryMask := mat.NewDense(cz.RawMatrix().Rows, cz.RawMatrix().Cols, nil)

		// keep it simple
		if training && nn.dropoutRate > 0 && l < len(nn.layers)-1 {
			scale := 1.0 / (1.0 - nn.dropoutRate)
			binaryMask.Apply(func(i, j int, v float64) float64 {
				if rand.Float64() <= nn.dropoutRate {
					return 0
				}
				return scale
			}, binaryMask)
		} else {
			binaryMask.Apply(func(i, j int, v float64) float64 {
				return 1
			}, binaryMask)
		}
		ca.MulElem(ca, binaryMask)

		masks = append(masks, binaryMask)
		z = append(z, cz)
		a = append(a, ca)
		last = ca
	}

	return z, a, masks
}

func (l *Layer) activateAsync(x *mat.Dense) (z, a *mat.Dense) {
	// z = x * w + b
	// a = f(z)
	z = new(mat.Dense)
	a = new(mat.Dense)
	z.Mul(x, l.w)
	z.Apply(func(i, j int, v float64) float64 {
		return v + l.b.At(0, j)
	}, z)
	if l.activator.Identifier() == SOFTMAX {
		a = Softmax(z)
	} else {
		a.Apply(func(_, _ int, v float64) float64 {
			return l.activator.Activate(v)
		}, z)
	}
	return z, a
}

func sumCols(m *mat.Dense) *mat.Dense {
	rows, cols := m.Dims()
	out := make([]float64, cols)
	raw := m.RawMatrix().Data
	stride := m.RawMatrix().Stride
	for r := range rows {
		off := r * stride
		for c := range cols {
			out[c] += raw[off+c]
		}
	}
	return mat.NewDense(1, cols, out)
}

// GetWeights returns all weights and biases flattened
func (nn *Network) GetWeights() []float64 {
	weights := make([]float64, 0)
	for _, l := range nn.layers {
		// weights
		wData := l.w.RawMatrix().Data
		// Ensure we copy the data if it's not contiguous or if we want to be safe
		// mat.Dense Data is a slice, so it's contiguous in memory for the backing array
		// but let's just append
		weights = append(weights, wData...)

		// biases
		bData := l.b.RawMatrix().Data
		weights = append(weights, bData...)
	}
	return weights
}

// SetWeights sets all weights and biases from a flat slice
func (nn *Network) SetWeights(weights []float64) {
	offset := 0
	for _, l := range nn.layers {
		// Weights
		r, c := l.w.Dims()
		count := r * c
		if offset+count > len(weights) {
			panic("not enough weights")
		}

		// Create new dense with data copy to ensure we don't reference the input slice
		wData := make([]float64, count)
		copy(wData, weights[offset:offset+count])
		l.w = mat.NewDense(r, c, wData)
		offset += count

		// Biases
		r, c = l.b.Dims()
		count = r * c
		if offset+count > len(weights) {
			panic("not enough weights for bias")
		}

		bData := make([]float64, count)
		copy(bData, weights[offset:offset+count])
		l.b = mat.NewDense(r, c, bData)
		offset += count
	}
}

// GetWeightCount returns the total number of parameters
func (nn *Network) GetWeightCount() int {
	count := 0
	for _, l := range nn.layers {
		r, c := l.w.Dims()
		count += r * c
		r, c = l.b.Dims()
		count += r * c
	}
	return count
}
