package judge

import (
	"context"
	"sync"
	"time"
)

// RateLimit wraps a JudgeFunc with a token-bucket rate limiter.
func RateLimit(j JudgeFunc, rps float64, burst int) JudgeFunc {
	if rps <= 0 {
		return j
	}
	if burst < 1 {
		burst = 1
	}
	var mu sync.Mutex
	tokens := float64(burst)
	last := time.Now()
	return func(ctx context.Context, prompt string) (string, error) {
		for {
			mu.Lock()
			now := time.Now()
			tokens += now.Sub(last).Seconds() * rps
			if tokens > float64(burst) {
				tokens = float64(burst)
			}
			last = now
			if tokens >= 1 {
				tokens--
				mu.Unlock()
				return j(ctx, prompt)
			}
			wait := time.Duration((1 - tokens) / rps * float64(time.Second))
			mu.Unlock()

			select {
			case <-time.After(wait):
			case <-ctx.Done():
				return "", ctx.Err()
			}
			// Re-check under the lock: several waiters may wake together, but
			// only the ones that actually get a token may call the judge.
		}
	}
}
