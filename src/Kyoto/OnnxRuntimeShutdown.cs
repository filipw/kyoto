using Microsoft.ML.OnnxRuntime;

namespace Kyoto;

/// <summary>
/// Coordinates deterministic teardown of ONNX Runtime native resources at process exit.
/// <para>
/// ONNX Runtime's native env (and its logging manager) is a global whose C++ destructor runs via the
/// C runtime's atexit handlers. On macOS/Linux that destructor can run while the GC finalizer thread is
/// still releasing inference sessions, and the two race on the env's logging mutex - the process then
/// aborts with "mutex lock failed: Invalid argument" (a static-destruction-order race). Releasing the
/// sessions and then the env deterministically during *managed* shutdown - which runs before the native
/// atexit destructors - means the native teardown happens once, in order, with nothing left to race.
/// </para>
/// <para>
/// A session that another thread is running cannot be released: that is a segmentation fault. Shutdown
/// waits for the forward passes in progress, for a limited time, and starts no new ones. A session that
/// is still running after that is left alone.
/// </para>
/// </summary>
internal static class OnnxRuntimeShutdown
{
    private static readonly object _lock = new();
    private static readonly List<Func<TimeSpan, bool>> _sessionDisposers = [];

    // For all pools together. One forward pass takes a fraction of a second to a few seconds, and
    // container runtimes kill a process some 10 seconds after asking it to stop.
    private static readonly TimeSpan _maxWait = TimeSpan.FromSeconds(5);

    private static bool _hookRegistered;
    private static volatile bool _shutDown;
    private static int _shutDownThread;

    /// <summary>
    /// Installs the single process-exit hook (idempotent) that disposes the shared <see cref="OrtEnv"/>
    /// at managed shutdown. Called whenever a session is created so the env is always torn down cleanly,
    /// even on paths that do not use the pool.
    /// </summary>
    public static void EnsureHookRegistered()
    {
        lock (_lock)
        {
            if (_hookRegistered)
                return;

            _hookRegistered = true;
            AppDomain.CurrentDomain.ProcessExit += (_, _) => ShutDown();
        }
    }

    /// <summary>
    /// Registers a callback that releases a pool's native sessions, run before the env is disposed. It
    /// gets the longest time to wait for sessions in use, returns whether all were released, and may be
    /// called again if not. Returns <c>false</c>, without registering it, once shutdown has begun.
    /// </summary>
    public static bool RegisterSessionDisposer(Func<TimeSpan, bool> disposeSessions)
    {
        lock (_lock)
        {
            if (_shutDown)
                return false;

            _sessionDisposers.Add(disposeSessions);
        }

        EnsureHookRegistered();
        return true;
    }

    /// <summary>
    /// Holds a thread that would start work during shutdown until the process has exited. Returns at
    /// once when the process is not shutting down or this is the thread doing it, and after a while in
    /// any case: something in the application's own exit handling may be waiting for the thread.
    /// </summary>
    public static void WaitForExit()
    {
        if (_shutDown && Environment.CurrentManagedThreadId != _shutDownThread)
            Thread.Sleep(_maxWait * 2);
    }

    private static void ShutDown()
    {
        Func<TimeSpan, bool>[] disposers;
        lock (_lock)
        {
            if (_shutDown)
                return;
            _shutDownThread = Environment.CurrentManagedThreadId;
            _shutDown = true;

            disposers = [.. _sessionDisposers];
            _sessionDisposers.Clear();
        }

        // outside the lock, which a model being loaded needs. First close every pool, then wait.
        var deadline = Environment.TickCount64 + (long)_maxWait.TotalMilliseconds;
        var busy = disposers.Where(dispose => !dispose(TimeSpan.Zero)).ToList();
        foreach (var dispose in busy)
            dispose(TimeSpan.FromMilliseconds(Math.Max(0, deadline - Environment.TickCount64)));

        // dispose the env last, after every session, so its native destructor runs once while the
        // runtime is still healthy rather than racing the atexit path. Also when a session is still
        // running: left to the atexit path, the process aborts.
        try { OrtEnv.Instance().Dispose(); }
        catch { /* env may already be gone */ }
    }
}
