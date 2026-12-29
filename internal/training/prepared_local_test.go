// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"bytes"
	"encoding/json"
	"io"
	"reflect"
	"strings"
	"testing"
	"time"
)

func localPreparedRequest(t *testing.T) Request {
	t.Helper()
	parameters, err := ResolveParameters(Parameters{Steps: 2, BatchSize: 4, GradientAccumulation: 2, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	return Request{
		Parameters: parameters, Objective: "causal-language-modeling",
		Parallelism:  Parallelism{DataPlane: DataPlaneLocal},
		RunBOMSHA256: strings.Repeat("a", 64), PreparedCacheDirectory: t.TempDir(),
		Records: sliceRecordSource{{ID: "one", Text: "abcdefghijklmn", Corpus: "books"}},
	}
}

func buildLocalPreparedCache(t *testing.T, request Request) {
	t.Helper()
	events := make(chan Event, 8)
	request.Report = func(e Event) { events <- e }
	begin := workerBeginFromRequest(request)
	foreground, stop, err := startPreparedCacheBuilder(t.Context(), request, begin)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	if foreground.PreparedCacheDirectory != "" {
		t.Fatal("local training did not start an independent cache builder")
	}
	deadline := time.After(5 * time.Second)
	for ready := false; !ready; {
		select {
		case event := <-events:
			if strings.Contains(event.Message, "unavailable") {
				t.Fatal(event.Message)
			}
			ready = strings.Contains(event.Message, "persisted and indexed")
		case <-deadline:
			t.Fatal("local cache did not complete")
		}
	}
}

func TestLocalPreparedResumeSkipsPrefix(t *testing.T) {
	request := localPreparedRequest(t)
	buildLocalPreparedCache(t, request)
	request.Resume = &ResumePoint{Step: 1}
	request.Records = refusingRecordSource{}
	resumed, release, err := startPreparedCacheBuilder(t.Context(), request, workerBeginFromRequest(request))
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	var out bytes.Buffer
	if err := WriteWorkerInput(t.Context(), &out, resumed, request.Records, sliceRecordSource{{Text: "held out"}}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"prepared_stream":true`) || !strings.Contains(out.String(), `"data_plane":"local"`) {
		t.Fatalf("missing prepared stream signal or changed placement: %s", out.String())
	}
	var kinds []string
	var sequences []PreparedSequence
	decoder := json.NewDecoder(&out)
	for {
		var frame WorkerInputFrame
		if err := decoder.Decode(&frame); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		kinds = append(kinds, frame.Kind)
		if frame.Sequence != nil {
			sequences = append(sequences, *frame.Sequence)
		}
	}
	if !reflect.DeepEqual(kinds, []string{"begin", "evaluation_record", "sequence", "sequence", "micro_batch_end", "sequence", "end"}) {
		t.Fatalf("resumed frames = %v", kinds)
	}
	if sequences[0].Ordinal != 4 || !reflect.DeepEqual(sequences[0].Tokens, []int{'i' + 3, 'j' + 3, 'k' + 3}) || sequences[2].Ordinal != 6 || sequences[2].Tokens[2] != 2 || sequences[2].Consumption["books"] != 2 {
		t.Fatalf("wrong checkpoint suffix: %+v", sequences)
	}
}

func TestLocalPreparedResumeWithoutCache(t *testing.T) {
	req := localPreparedRequest(t)
	req.Resume = &ResumePoint{Step: 1}
	req.PreparedCacheMaxBytes = 1
	records, _, err := tokenizedWorkerSources(req)
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := WriteWorkerInput(t.Context(), &out, workerBeginFromRequest(req), records, nil); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), `"ordinal":4`) || strings.Contains(out.String(), `"ordinal":3`) {
		t.Fatalf("incorrect uncached suffix: %s", out.String())
	}
	ready, err := preparedCacheReady(workerBeginFromRequest(req))
	if err != nil || ready {
		t.Fatalf("oversized stream ready=%t err=%v", ready, err)
	}

	req.PreparedCacheDirectory = ""
	out.Reset()
	if err := WriteWorkerInput(t.Context(), &out, workerBeginFromRequest(req), req.Records, nil); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(out.String(), "prepared_stream") || !strings.Contains(out.String(), `"kind":"record"`) {
		t.Fatalf("expected ordinary Python replay: %s", out.String())
	}
}

func TestLocalPreparedResumeRebuildsMissingCacheInBackground(t *testing.T) {
	req := localPreparedRequest(t)
	req.Resume = &ResumePoint{Step: 1}
	buildLocalPreparedCache(t, req)
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(req), refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
}

func TestLocalPreparedRejectsInconsistentPlacement(t *testing.T) {
	req := localPreparedRequest(t)
	req.Parallelism.WorldSize = 2
	records, _, err := tokenizedWorkerSources(req)
	if err != nil {
		t.Fatal(err)
	}
	err = WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(req), records, nil)
	if err == nil || !strings.Contains(err.Error(), "topology") {
		t.Fatalf("multi-rank local stream: %v", err)
	}
}

func TestLocalPreparedEligibility(t *testing.T) {
	request := localPreparedRequest(t)
	for _, tc := range []struct {
		name string
		edit func(*Request)
		want bool
	}{
		{"implicit singleton", func(r *Request) { r.Parallelism = Parallelism{} }, true},
		{"explicit singleton", func(r *Request) {
			r.Parallelism = Parallelism{DataPlane: DataPlaneLocal, Nodes: 1, WorldSize: 1, GPUsPerNode: 1}
		}, true},
		{"evaluation", func(r *Request) { r.EvaluateOnly = true }, false},
		{"missing binding", func(r *Request) { r.RunBOMSHA256 = "" }, false},
		{"rank zero", func(r *Request) { r.Parallelism.DataPlane = DataPlaneRankZero }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := request
			tc.edit(&req)
			begin := workerBeginFromRequest(req)
			records, _, err := tokenizedWorkerSources(req)
			if err != nil {
				t.Fatal(err)
			}
			var out bytes.Buffer
			if err := WriteWorkerInput(t.Context(), &out, begin, records, nil); err != nil {
				t.Fatal(err)
			}
			if strings.Contains(out.String(), `"kind":"sequence"`) != tc.want {
				t.Fatalf("expected prepared input=%t", tc.want)
			}
		})
	}
}
