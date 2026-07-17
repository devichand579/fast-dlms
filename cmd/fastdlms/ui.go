package main

import (
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/charmbracelet/lipgloss"
)

// Styles — one small palette used consistently across every subcommand.
// lipgloss degrades to plain text automatically on dumb/non-TTY outputs.
var (
	accent    = lipgloss.NewStyle().Foreground(lipgloss.Color("212")) // pink-ish: brand/prompt
	dim       = lipgloss.NewStyle().Foreground(lipgloss.Color("245")) // stats, hints
	errStyle  = lipgloss.NewStyle().Foreground(lipgloss.Color("203")) // errors
	okStyle   = lipgloss.NewStyle().Foreground(lipgloss.Color("114")) // success
	boldStyle = lipgloss.NewStyle().Bold(true)
)

// stderrIsTTY gates all \r-redraw animation (spinner, progress bars):
// on pipes/CI logs, redrawing floods the capture with every frame, so
// animation only runs on a real terminal.
var stderrIsTTY = func() bool {
	st, err := os.Stderr.Stat()
	return err == nil && st.Mode()&os.ModeCharDevice != 0
}()

// spinner shows an animated status line on stderr until Stop is called —
// used while the ~10GB mmap'd model pages in and pipelines compile, which
// otherwise looks like a silent hang. Writes to stderr so piped stdout
// stays clean; a no-op on non-TTY stderr.
type spinner struct {
	stop chan struct{}
	done sync.WaitGroup
}

func startSpinner(message string) *spinner {
	s := &spinner{stop: make(chan struct{})}
	if !stderrIsTTY {
		return s
	}
	frames := []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
	s.done.Add(1)
	go func() {
		defer s.done.Done()
		i := 0
		ticker := time.NewTicker(80 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-s.stop:
				fmt.Fprintf(os.Stderr, "\r\033[K")
				return
			case <-ticker.C:
				fmt.Fprintf(os.Stderr, "\r%s %s", accent.Render(frames[i%len(frames)]), dim.Render(message))
				i++
			}
		}
	}()
	return s
}

func (s *spinner) Stop() {
	close(s.stop)
	s.done.Wait()
}

// progressBar renders one \r-updating download bar on stderr:
//
//	model-00001-of-00004.safetensors  ████████░░░░░░░  52%  2.4 GB/4.9 GB  87 MB/s
type progressBar struct {
	label   string
	total   int64
	start   time.Time
	lastREN time.Time
}

func newProgressBar(label string, total int64) *progressBar {
	return &progressBar{label: label, total: total, start: time.Now()}
}

func (p *progressBar) Update(done int64) {
	if !stderrIsTTY {
		return // Finish prints the one-line summary instead
	}
	// Rate-limit redraws; always draw completion.
	if time.Since(p.lastREN) < 100*time.Millisecond && done < p.total {
		return
	}
	p.lastREN = time.Now()

	const width = 24
	frac := 0.0
	if p.total > 0 {
		frac = float64(done) / float64(p.total)
	}
	filled := int(frac * width)
	if filled > width {
		filled = width
	}
	bar := accent.Render(strings.Repeat("█", filled)) + dim.Render(strings.Repeat("░", width-filled))

	elapsed := time.Since(p.start).Seconds()
	speed := ""
	if elapsed > 0.5 {
		speed = fmt.Sprintf("  %s/s", humanBytes(int64(float64(done)/elapsed)))
	}
	fmt.Fprintf(os.Stderr, "\r\033[K  %-38s %s %3.0f%%  %s/%s%s",
		p.label, bar, frac*100, humanBytes(done), humanBytes(p.total), dim.Render(speed))
}

func (p *progressBar) Finish() {
	if !stderrIsTTY {
		fmt.Fprintf(os.Stderr, "  %-38s %s in %.0fs\n", p.label, humanBytes(p.total), time.Since(p.start).Seconds())
		return
	}
	p.Update(p.total)
	fmt.Fprintf(os.Stderr, "\n")
}

func humanBytes(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.1f GB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.0f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.0f KB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}
