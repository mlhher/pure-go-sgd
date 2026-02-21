package neural

import (
	"math"
)

type ActivationIdentifier uint8

const (
	IDENTITY ActivationIdentifier = iota
	RELU
	SIGMOID
	TANH
	SOFTMAX // proxy as identity
)

type Activator interface {
	Activate(float64) float64
	Identifier() ActivationIdentifier
	Derive(float64) float64
}

func NewActivator(id ActivationIdentifier) Activator {
	switch id {
	case IDENTITY:
		return &Identity{}
	case RELU:
		return &Relu{}
	case SIGMOID:
		return &Sigmoid{}
	case TANH:
		return &Tanh{}
	case SOFTMAX:
		return &SoftmaxProxy{}
	default:
		panic("invalid activation identifier")
	}
}

func NewActivators(ids []ActivationIdentifier) []Activator {
	activators := make([]Activator, 0)
	for _, id := range ids {
		activators = append(activators, NewActivator(id))
	}
	return activators
}

type SoftmaxProxy struct{}

func (s *SoftmaxProxy) Activate(x float64) float64 {
	panic("this should not be called")
}

func (i *SoftmaxProxy) Identifier() ActivationIdentifier {
	return SOFTMAX
}

func (i *SoftmaxProxy) Derive(x float64) float64 {
	panic("this should not be called")
}

type Identity struct{}

func (i *Identity) Activate(x float64) float64 {
	return x
}

func (i *Identity) Identifier() ActivationIdentifier {
	return IDENTITY
}

func (i *Identity) Derive(x float64) float64 {
	return 1
}

type Relu struct{}

func (r *Relu) Activate(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0
}

func (r *Relu) Identifier() ActivationIdentifier {
	return RELU
}

func (r *Relu) Derive(x float64) float64 {
	if x > 0 {
		return 1
	}
	return 0
}

type Sigmoid struct{}

func (s *Sigmoid) Activate(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

func (s *Sigmoid) Identifier() ActivationIdentifier {
	return SIGMOID
}

func (s *Sigmoid) Derive(x float64) float64 {
	ss := s.Activate(x)
	return ss * (1 - ss)
}

type Tanh struct{}

func (t *Tanh) Activate(x float64) float64 {
	return math.Tanh(x)
}

func (t *Tanh) Identifier() ActivationIdentifier {
	return TANH
}

func (t *Tanh) Derive(x float64) float64 {
	return 1 - math.Pow(math.Tanh(x), 2)
}
