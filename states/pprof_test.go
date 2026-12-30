package states

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/birdwatcher/models"
	"github.com/milvus-io/birdwatcher/states/kv"
)

// pprofTestKV is a minimal kv.MetaKV fake that serves a fixed list of
// sessions for common.ListSessions to consume.
type pprofTestKV struct {
	kv.MetaKV

	sessions []*models.Session
}

func (k *pprofTestKV) LoadWithPrefix(ctx context.Context, prefix string, opts ...kv.LoadOption) ([]string, []string, error) {
	keys := make([]string, 0, len(k.sessions))
	vals := make([]string, 0, len(k.sessions))
	for _, session := range k.sessions {
		bs, err := json.Marshal(session)
		if err != nil {
			return nil, nil, err
		}
		keys = append(keys, fmt.Sprintf("%s/%d", prefix, session.ServerID))
		vals = append(vals, string(bs))
	}
	return keys, vals, nil
}

// readTarEntries extracts every entry name and payload from a gzip'd tar file.
func readTarEntries(t *testing.T, path string) map[string][]byte {
	t.Helper()

	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()

	gr, err := gzip.NewReader(f)
	require.NoError(t, err)
	defer gr.Close()

	tr := tar.NewReader(gr)
	entries := map[string][]byte{}
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)

		bs, err := io.ReadAll(tr)
		require.NoError(t, err)
		entries[hdr.Name] = bs
	}
	return entries
}

// runPprof runs the pprof fetch with the archive written to dir and all
// progress/failure messages captured in a buffer, so tests never touch the
// process-wide working directory or os.Stdout and can run in parallel.
func runPprof(s *InstanceState, p *PprofParam, dir string) (string, error) {
	var buf bytes.Buffer
	err := s.fetchPprof(context.Background(), p, pprofFetchOptions{
		outputDir: dir,
		out:       &buf,
	})
	return buf.String(), err
}

// defaultPprofTimeout returns the default a user gets when omitting --timeout.
func defaultPprofTimeout(t *testing.T) string {
	t.Helper()
	field, ok := reflect.TypeOf(PprofParam{}).FieldByName("Timeout")
	require.True(t, ok)
	return field.Tag.Get("default")
}

func TestGetPprofCommandSkipsUnreachableNode(t *testing.T) {
	t.Parallel()

	// a fake pprof endpoint that returns real data for the "good" node.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("REAL-GOROUTINE-DUMP-DATA"))
	}))
	defer srv.Close()

	_, portStr, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	port, err := strconv.ParseInt(portStr, 10, 64)
	require.NoError(t, err)

	// the pprof port is shared across every node (it comes from PprofParam,
	// not the session's own address), so simulate an unreachable node with a
	// distinct loopback IP that nothing listens on rather than a dead port.
	goodSession := &models.Session{ServerID: 1, ServerName: "nodeA", Address: fmt.Sprintf("127.0.0.1:%d", port)}
	badSession := &models.Session{ServerID: 2, ServerName: "nodeB", Address: "127.0.0.2:1"}

	s := &InstanceState{
		client:   &pprofTestKV{sessions: []*models.Session{goodSession, badSession}},
		basePath: "by-dev/meta",
	}

	dir := t.TempDir()
	out, cmdErr := runPprof(s, &PprofParam{Type: "goroutine", Port: port, Timeout: defaultPprofTimeout(t)}, dir)
	require.ErrorContains(t, cmdErr, "failed to fetch goroutine pprof from 1 node(s): nodeB-2")

	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 1, "expected exactly one archive file to be created")

	entries := readTarEntries(t, filepath.Join(dir, files[0].Name()))

	// the unreachable node must not produce a fabricated archive entry.
	_, hasFailedEntry := entries["nodeB_2_goroutine"]
	require.False(t, hasFailedEntry, "unreachable node must not appear in the archive")

	// the reachable node's real data must be archived intact.
	require.Equal(t, []byte("REAL-GOROUTINE-DUMP-DATA"), entries["nodeA_1_goroutine"])
	require.Len(t, entries, 1)

	require.Contains(t, out, "failed to fetch goroutine pprof from nodeB-2")
	require.NotContains(t, out, "failed to fetch goroutine pprof from nodeA-1")
}

func TestGetPprofCommandTreatsNonOKStatusAsFailure(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("<html>error page</html>"))
	}))
	defer srv.Close()

	_, portStr, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	port, err := strconv.ParseInt(portStr, 10, 64)
	require.NoError(t, err)

	session := &models.Session{ServerID: 1, ServerName: "nodeA", Address: fmt.Sprintf("127.0.0.1:%d", port)}

	s := &InstanceState{
		client:   &pprofTestKV{sessions: []*models.Session{session}},
		basePath: "by-dev/meta",
	}

	dir := t.TempDir()
	out, cmdErr := runPprof(s, &PprofParam{Type: "goroutine", Port: port, Timeout: defaultPprofTimeout(t)}, dir)
	require.ErrorContains(t, cmdErr, "failed to fetch goroutine pprof from 1 node(s): nodeA-1")

	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 1)

	entries := readTarEntries(t, filepath.Join(dir, files[0].Name()))
	require.Empty(t, entries, "a non-2xx response must not be archived as real profile data")

	require.Contains(t, out, "unexpected status code 500")
}

func TestGetPprofCommandTimesOutOnHungNode(t *testing.T) {
	t.Parallel()

	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	defer srv.Close()
	defer close(release)

	_, portStr, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	port, err := strconv.ParseInt(portStr, 10, 64)
	require.NoError(t, err)

	session := &models.Session{ServerID: 1, ServerName: "nodeA", Address: fmt.Sprintf("127.0.0.1:%d", port)}
	s := &InstanceState{
		client:   &pprofTestKV{sessions: []*models.Session{session}},
		basePath: "by-dev/meta",
	}
	dir := t.TempDir()

	type runResult struct {
		out string
		err error
	}
	done := make(chan runResult, 1)
	go func() {
		out, err := runPprof(s, &PprofParam{Type: "goroutine", Port: port, Timeout: "200ms"}, dir)
		done <- runResult{out: out, err: err}
	}()

	select {
	case res := <-done:
		require.ErrorContains(t, res.err, "failed to fetch goroutine pprof from 1 node(s): nodeA-1")
		out := res.out
		require.Contains(t, out, "failed to fetch goroutine pprof from nodeA-1")
	case <-time.After(10 * time.Second):
		t.Fatal("GetPprofCommand did not return for a hung node")
	}
}

func TestGetPprofCommandSucceedsWithRaisedTimeout(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("HEAP-DATA"))
	}))
	defer srv.Close()

	_, portStr, err := net.SplitHostPort(srv.Listener.Addr().String())
	require.NoError(t, err)
	port, err := strconv.ParseInt(portStr, 10, 64)
	require.NoError(t, err)

	s := &InstanceState{
		client:   &pprofTestKV{sessions: []*models.Session{{ServerID: 1, ServerName: "nodeA", Address: srv.Listener.Addr().String()}}},
		basePath: "by-dev/meta",
	}

	dir := t.TempDir()
	out, err := runPprof(s, &PprofParam{Type: "heap", Port: port, Timeout: "10m"}, dir)
	require.NoError(t, err)
	require.Contains(t, out, "pprof metrics fetch done")

	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 1)
	require.Equal(t, map[string][]byte{"nodeA_1_heap": []byte("HEAP-DATA")}, readTarEntries(t, filepath.Join(dir, files[0].Name())))
}

func TestGetPprofCommandRejectsInvalidTimeout(t *testing.T) {
	t.Parallel()

	for _, timeout := range []string{"", "abc", "0s", "-1s"} {
		dir := t.TempDir()
		_, err := runPprof(&InstanceState{}, &PprofParam{Type: "heap", Timeout: timeout}, dir)
		require.ErrorContains(t, err, "invalid --timeout", "timeout %q", timeout)

		files, err := os.ReadDir(dir)
		require.NoError(t, err)
		require.Empty(t, files, "no archive should be created for timeout %q", timeout)
	}
}

// failingFile accepts space bytes before rejecting writes, like a disk filling
// up, and always fails to close.
type failingFile struct{ space int }

func (f *failingFile) Write(p []byte) (int, error) {
	if len(p) > f.space {
		return 0, errors.New("disk full")
	}
	f.space -= len(p)
	return len(p), nil
}

func (f *failingFile) Close() error { return errors.New("close failed") }

func TestCloseAllReportsArchiveErrors(t *testing.T) {
	t.Parallel()

	gw := gzip.NewWriter(&failingFile{})
	err := closeAll(tar.NewWriter(gw), gw, &failingFile{})
	require.ErrorContains(t, err, "disk full")
	require.ErrorContains(t, err, "close failed")

	require.NoError(t, closeAll(gzip.NewWriter(io.Discard)))
}

func TestGetPprofCommandReportsArchiveFailure(t *testing.T) {
	t.Parallel()

	// random data does not compress, so archive size tracks payload size.
	payload := make([]byte, 256<<10)
	_, err := rand.Read(payload)
	require.NoError(t, err)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(payload)
	}))
	defer srv.Close()

	addr := srv.Listener.Addr().String()
	_, portStr, err := net.SplitHostPort(addr)
	require.NoError(t, err)
	port, err := strconv.ParseInt(portStr, 10, 64)
	require.NoError(t, err)

	cases := []struct {
		name     string
		space    int
		archived int
		wantErrs []string
	}{
		{"disk fills up on the second node", len(payload) * 3 / 2, 1, []string{"failed to write pprof: disk full", "failed to finalize archive file"}},
		{"only close fails", len(payload) * 4, 2, []string{"failed to finalize archive file", "close failed"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := &InstanceState{
				client: &pprofTestKV{sessions: []*models.Session{
					{ServerID: 1, ServerName: "nodeA", Address: addr},
					{ServerID: 2, ServerName: "nodeB", Address: addr},
				}},
				basePath: "by-dev/meta",
			}

			var out bytes.Buffer
			err := s.fetchPprof(context.Background(), &PprofParam{Type: "heap", Port: port, Timeout: defaultPprofTimeout(t)}, pprofFetchOptions{
				out:     &out,
				archive: &failingFile{space: tc.space},
			})
			for _, want := range tc.wantErrs {
				require.ErrorContains(t, err, want)
			}
			require.Equal(t, tc.archived, strings.Count(out.String(), "added into archive file"))
			require.NotContains(t, out.String(), "pprof metrics fetch done")
		})
	}
}
