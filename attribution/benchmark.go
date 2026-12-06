package attribution

import (
	"context"
	"fmt"

	"github.com/sscodeai/proctor/trajectory"
)

// BenchmarkCase is one labeled attribution example.
type BenchmarkCase struct {
	Name     string
	Sample   trajectory.Sample
	Results  []trajectory.Result
	Expected RootCauseCategory
}

// CategoryScore is precision/recall/F1 for one root-cause category.
type CategoryScore struct {
	Precision float64 `json:"precision"`
	Recall    float64 `json:"recall"`
	F1        float64 `json:"f1"`
	Support   int     `json:"support"`
}

// BenchmarkResult summarizes attribution accuracy over labeled cases.
type BenchmarkResult struct {
	Cases       int                       `json:"cases"`
	Accuracy    float64                   `json:"accuracy"`
	PerCategory map[string]CategoryScore  `json:"per_category"`
	Confusion   map[string]map[string]int `json:"confusion"`
}

// Benchmark runs the analyzer over labeled cases and computes multi-class
// precision / recall / F1 plus a confusion matrix.
func Benchmark(cases []BenchmarkCase, analyzer Analyzer) (BenchmarkResult, error) {
	res := BenchmarkResult{
		Cases:       len(cases),
		PerCategory: map[string]CategoryScore{},
		Confusion:   map[string]map[string]int{},
	}
	if len(cases) == 0 {
		return res, fmt.Errorf("no benchmark cases")
	}

	correct := 0
	preds := make([]RootCauseCategory, len(cases))
	for i, c := range cases {
		attr, err := analyzer.Analyze(context.Background(), c.Sample, c.Results)
		if err != nil {
			return res, fmt.Errorf("%s: %w", c.Name, err)
		}
		pred := attr.RootCause.Category
		preds[i] = pred
		if pred == c.Expected {
			correct++
		}
		if res.Confusion[string(c.Expected)] == nil {
			res.Confusion[string(c.Expected)] = map[string]int{}
		}
		res.Confusion[string(c.Expected)][string(pred)]++
	}
	res.Accuracy = float64(correct) / float64(len(cases))

	categories := map[RootCauseCategory]bool{}
	for i, c := range cases {
		categories[c.Expected] = true
		categories[preds[i]] = true
	}

	for cat := range categories {
		tp, fp, fn, support := 0, 0, 0, 0
		for i, c := range cases {
			if c.Expected == cat {
				support++
				if preds[i] == cat {
					tp++
				} else {
					fn++
				}
			} else if preds[i] == cat {
				fp++
			}
		}
		precision := safeRatio(float64(tp), float64(tp+fp))
		recall := safeRatio(float64(tp), float64(tp+fn))
		f1 := safeRatio(2*precision*recall, precision+recall)
		res.PerCategory[string(cat)] = CategoryScore{
			Precision: precision, Recall: recall, F1: f1, Support: support,
		}
	}
	return res, nil
}

func safeRatio(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}
