package metrics

import (
	"context"
	"fmt"
	"math"

	"github.com/sscodeai/proctor/trajectory"
)

// RunRepeats evaluates every metric N times, preserving per-run results.
func RunRepeats(ctx context.Context, s trajectory.Sample, ms []Metric, repeats int) ([][]trajectory.Result, error) {
	if repeats < 1 {
		repeats = 1
	}
	runs := make([][]trajectory.Result, 0, repeats)
	for i := 0; i < repeats; i++ {
		results, err := RunAll(ctx, s, ms)
		if err != nil {
			return nil, err
		}
		runs = append(runs, results)
	}
	return runs, nil
}

// AggregateRuns collapses repeated metric results into one result per metric.
// Pass/fail uses majority voting, score is the mean, and repeated runs expose
// pass rate / standard deviation for statistical comparisons.
func AggregateRuns(runs [][]trajectory.Result) []trajectory.Result {
	if len(runs) == 0 {
		return nil
	}
	metricCount := len(runs[0])
	out := make([]trajectory.Result, 0, metricCount)
	for i := 0; i < metricCount; i++ {
		results := make([]trajectory.Result, 0, len(runs))
		for _, run := range runs {
			if i >= len(run) {
				continue
			}
			results = append(results, run[i])
		}
		out = append(out, aggregate(results))
	}
	return out
}

func aggregate(results []trajectory.Result) trajectory.Result {
	if len(results) == 0 {
		return trajectory.Result{StepIdx: -1}
	}
	n := len(results)
	first := results[0]
	passCount := 0
	skippedCount := 0
	scoreSum := 0.0
	scoreSqSum := 0.0
	stepCounts := map[int]int{}

	for _, r := range results {
		if r.Passed {
			passCount++
		}
		if r.Skipped {
			skippedCount++
		}
		scoreSum += r.Score
		scoreSqSum += r.Score * r.Score
		if !r.Passed && r.Located && r.StepIdx >= 0 {
			stepCounts[r.StepIdx]++
		}
	}

	score := scoreSum / float64(n)
	variance := scoreSqSum/float64(n) - score*score
	if variance < 0 {
		variance = 0
	}
	stddev := math.Sqrt(variance)

	stepIdx := -1
	best := 0
	for idx, count := range stepCounts {
		if count > best || (count == best && (stepIdx == -1 || idx < stepIdx)) {
			stepIdx = idx
			best = count
		}
	}

	passed := passCount*2 > n
	skipped := skippedCount == n
	reason := first.Reason
	if n > 1 {
		reason = fmt.Sprintf("%s (%d/%d repeats passed)", reason, passCount, n)
	}
	agg := trajectory.Result{
		Metric:  first.Metric,
		Passed:  passed,
		Score:   score,
		Reason:  reason,
		StepIdx: stepIdx,
		Located: stepIdx >= 0,
		Skipped: skipped,
	}
	if n > 1 {
		agg.Repeats = n
		agg.PassCount = passCount
		agg.PassRate = float64(passCount) / float64(n)
		agg.ScoreStdDev = stddev
	}
	return agg
}
