package neural

import (
	"gonum.org/v1/gonum/mat"
)

// MatMul performs matrix multiplication: C = A * B
// It supports transposing A or B before multiplication.
// TODO: NO cgo/CUDA to see here. As thus this can be inlined.
func MatMul(transposeA, transposeB bool, a, b *mat.Dense) *mat.Dense {
	cc := new(mat.Dense)
	if transposeA {
		cc.Mul(a.T(), b)
	} else if transposeB {
		cc.Mul(a, b.T())
	} else {
		cc.Mul(a, b)
	}
	return cc
}
