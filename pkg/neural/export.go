package neural

import (
	"encoding/json"
	"fmt"
	"os"

	"gonum.org/v1/gonum/mat"
)

func (nn *Network) Save(filename string) error {
	jsonData := map[string]interface{}{
		"LayerCount":   len(nn.layers),
		"LearningRate": nn.learningRate,
		"DropoutRate":  nn.dropoutRate,
	}

	for i := range nn.layers {
		activation := nn.layers[i].activator.Identifier()
		r, c := nn.layers[i].w.Dims()
		w := nn.layers[i].w.RawMatrix().Data
		b := nn.layers[i].b.RawMatrix().Data

		// Debug prints removed

		layerData := map[string]interface{}{
			"Activation": activation,
			"Rows":       r,
			"Cols":       c,
			"Weights":    floatToInterface(w),
			"Bias":       floatToInterface(b),
		}

		jsonData[fmt.Sprintf("Layer%d", i)] = layerData
	}

	jsonData2, err := json.MarshalIndent(jsonData, "", "    ")
	if err != nil {
		return err
	}

	return os.WriteFile(filename, jsonData2, 0600)
}

func (nn *Network) Load(filename string) error {
	file, err := os.Open(filename)
	if err != nil {
		return err
	}
	defer file.Close()

	// Decode the JSON data into a map
	var data map[string]interface{}
	decoder := json.NewDecoder(file)
	if err := decoder.Decode(&data); err != nil {
		return err
	}

	layerCount := int(data["LayerCount"].(float64))
	if lr, ok := data["LearningRate"].(float64); ok {
		nn.learningRate = lr
	}
	if dr, ok := data["DropoutRate"].(float64); ok {
		nn.dropoutRate = dr
	}

	// Reset layers
	nn.layers = make([]*Layer, 0)

	for i := range layerCount {
		l := &Layer{}
		if layer, ok := data[fmt.Sprintf("Layer%d", i)].(map[string]interface{}); ok {
			ac := layer["Activation"].(float64)
			l.activator = NewActivator(ActivationIdentifier(ac))

			r, c := 0, 0
			r = int(layer["Rows"].(float64))
			c = int(layer["Cols"].(float64))
			w := interfaceToFloat(layer["Weights"].([]interface{}))
			b := interfaceToFloat(layer["Bias"].([]interface{}))

			l.w = mat.NewDense(r, c, w)
			l.b = mat.NewDense(1, c, b)

			l.a = new(mat.Dense)
			l.e = new(mat.Dense)
			l.z = new(mat.Dense)
		}
		nn.layers = append(nn.layers, l)
	}

	return nil
}

func interfaceToFloat(x []interface{}) []float64 {
	k := make([]float64, 0)
	for i := range x {
		k = append(k, x[i].(float64))
	}
	return k
}

func floatToInterface(x []float64) []interface{} {
	k := make([]interface{}, 0)
	for i := range x {
		k = append(k, x[i])
	}
	return k
}
