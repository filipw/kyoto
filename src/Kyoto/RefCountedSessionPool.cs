namespace Kyoto;

/// <summary>
/// Process-wide, reference-counted cache of expensive resources (a loaded ONNX inference session with
/// its tokenizer) keyed by the files they were loaded from. Every caller pointing at the same files
/// shares one resource; it is disposed once every holder has disposed its lease. Each session type
/// owns one static instance of this pool.
/// </summary>
/// <remarks>
/// <see cref="Acquire"/> hands out a <see cref="Lease"/> per call. A lease releases its reference
/// exactly once however often it is disposed, and it is bound to the cache entry it was issued for,
/// so a stale or twice-disposed lease can never release a reference that belongs to another holder.
/// <para>
/// The resources are native: freeing one while another thread runs it is a segmentation fault, not an
/// exception. Anything that runs the resource therefore does so inside <see cref="Lease.Use"/>, which
/// holds a reference of its own, so disposing the lease meanwhile only frees the resource once the
/// run is over.
/// </para>
/// </remarks>
/// <typeparam name="TKey">The cache key (typically a record of the model file paths).</typeparam>
/// <typeparam name="TResource">The pooled resource.</typeparam>
internal sealed class RefCountedSessionPool<TKey, TResource>
    where TKey : notnull
    where TResource : class, IDisposable
{
    internal sealed class Entry
    {
        public required TKey Key { get; init; }

        /// <summary>Loaded by the first holder, outside the pool's lock.</summary>
        public required Lazy<TResource> Resource { get; init; }

        public int RefCount { get; set; }

        /// <summary>How many of the references are held by a run or a load in progress.</summary>
        public int InUse { get; set; }

        public bool Released { get; set; }
    }

    private readonly Dictionary<TKey, Entry> _cache = [];
    private readonly object _lock = new();
    private volatile bool _closed;

    public RefCountedSessionPool()
    {
        // release this pool's native sessions during managed shutdown, before ONNX Runtime's native
        // atexit destructors run. the coordinator disposes the shared OrtEnv last (see OnnxRuntimeShutdown).
        // a pool created after that has begun is never used
        if (!OnnxRuntimeShutdown.RegisterSessionDisposer(Close))
            _closed = true;
    }

    /// <summary>
    /// Closes the pool for good and frees its resources, waiting up to <paramref name="timeout"/> for
    /// runs and loads in progress. A resource still in use after that is left alone; call again to wait
    /// longer. Returns whether every resource was freed.
    /// </summary>
    internal bool Close(TimeSpan timeout)
    {
        var deadline = Environment.TickCount64 + (long)timeout.TotalMilliseconds;
        _closed = true;
        lock (_lock)
        {
            long remaining;
            while (_cache.Values.Any(e => e.InUse > 0) && (remaining = deadline - Environment.TickCount64) > 0)
                Monitor.Wait(_lock, (int)remaining);

            foreach (var entry in _cache.Values.Where(e => e.InUse == 0).ToList())
            {
                // one that fails to dispose must not keep the others from being freed
                try { Free(entry); }
                catch { /* closing - nothing useful to do with the exception */ }
            }

            return _cache.Count == 0;
        }
    }

    /// <summary>
    /// Returns a lease on the shared resource for <paramref name="key"/>, building the resource with
    /// <paramref name="factory"/> on first use. Dispose the lease to release the reference. If the
    /// factory throws, nothing is cached and the exception propagates. The factory runs outside the
    /// pool's lock, so loading one model does not hold up the runs of another; callers asking for the
    /// same key meanwhile wait for it.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The process is shutting down.</exception>
    public Lease Acquire(TKey key, Func<TResource> factory)
    {
        Entry? entry = null;
        lock (_lock)
        {
            if (!_closed)
            {
                if (!_cache.TryGetValue(key, out entry))
                {
                    entry = new Entry { Key = key, Resource = new Lazy<TResource>(factory) };
                    _cache[key] = entry;
                }

                // one reference for the lease, one until the resource is loaded
                entry.RefCount += 2;
                entry.InUse++;
            }
        }

        if (entry is null)
            throw Closed(this);

        try
        {
            _ = entry.Resource.Value;
            return new Lease(this, entry);
        }
        catch
        {
            lock (_lock)
            {
                // the next caller loads it anew
                Forget(entry);
                ReleaseReference(entry);
            }

            throw;
        }
        finally
        {
            EndUse(entry);
        }
    }

    // What to do on a closed pool. At process exit an exception would be unhandled on a plain thread and
    // turn a clean exit into a crash, so the thread is held until the process is gone.
    private static ObjectDisposedException Closed(object owner)
    {
        OnnxRuntimeShutdown.WaitForExit();
        return new ObjectDisposedException(owner.GetType().FullName, "The process is shutting down.");
    }

    private void Release(Entry entry)
    {
        lock (_lock)
            ReleaseReference(entry);
    }

    private void EndUse(Entry entry)
    {
        lock (_lock)
        {
            entry.InUse--;

            // Close may be waiting for this run; it continues once the lock is released
            Monitor.PulseAll(_lock);
            ReleaseReference(entry);
        }
    }

    // call with the lock held
    private void ReleaseReference(Entry entry)
    {
        // already freed by the shutdown hook
        if (entry.Released)
            return;

        entry.RefCount--;
        if (entry.RefCount > 0)
            return;

        Free(entry);
    }

    // call with the lock held
    private void Free(Entry entry)
    {
        entry.Released = true;
        Forget(entry);

        // not created if it failed to load
        if (entry.Resource.IsValueCreated)
            entry.Resource.Value.Dispose();
    }

    // call with the lock held
    private void Forget(Entry entry)
    {
        if (_cache.TryGetValue(entry.Key, out var current) && ReferenceEquals(current, entry))
            _cache.Remove(entry.Key);
    }

    private Usage BeginUse(Lease lease, Entry entry, object owner)
    {
        lock (_lock)
        {
            // checked under the lock: a lease disposed from here on gives up its own reference only
            ObjectDisposedException.ThrowIf(lease.IsDisposed, owner);
            if (!_closed)
            {
                entry.RefCount++;
                entry.InUse++;
                return new Usage(this, entry);
            }
        }

        throw Closed(owner);
    }

    /// <summary>Number of distinct loaded resources currently cached. For tests/diagnostics.</summary>
    public int ActiveCount
    {
        get { lock (_lock) { return _cache.Count; } }
    }

    /// <summary>One holder's reference to a pooled resource. Disposing it more than once is harmless.</summary>
    internal sealed class Lease : IDisposable
    {
        private readonly RefCountedSessionPool<TKey, TResource> _pool;
        private readonly Entry _entry;
        private int _disposed;

        internal Lease(RefCountedSessionPool<TKey, TResource> pool, Entry entry)
        {
            _pool = pool;
            _entry = entry;
        }

        /// <summary>Whether this lease has been disposed.</summary>
        public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

        /// <summary>
        /// Starts running the resource. It is not freed before the returned usage is disposed, even if
        /// this lease is.
        /// </summary>
        /// <param name="owner">The object an <see cref="ObjectDisposedException"/> names.</param>
        /// <exception cref="ObjectDisposedException">The lease has been disposed, or the process is shutting down.</exception>
        public Usage Use(object owner) => _pool.BeginUse(this, _entry, owner);

        /// <summary>The shared resource, for reading what does not touch native code. To run it, see <see cref="Use"/>.</summary>
        /// <exception cref="ObjectDisposedException">The lease has been disposed.</exception>
        public TResource GetResource(object owner)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, owner);
            return _entry.Resource.Value;
        }

        /// <summary>Releases this holder's reference; the pool frees the resource when the last one goes.</summary>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
                _pool.Release(_entry);
        }
    }

    /// <summary>A run of the resource in progress.</summary>
    internal sealed class Usage : IDisposable
    {
        private readonly RefCountedSessionPool<TKey, TResource> _pool;
        private readonly Entry _entry;
        private int _ended;

        internal Usage(RefCountedSessionPool<TKey, TResource> pool, Entry entry)
        {
            _pool = pool;
            _entry = entry;
        }

        public TResource Resource => _entry.Resource.Value;

        /// <summary>
        /// Lets a run that consists of several steps end between two of them at process exit. Call it
        /// when nothing of the last step (such as its results) is alive any more.
        /// </summary>
        /// <exception cref="ObjectDisposedException">The process is shutting down.</exception>
        public void ThrowIfShuttingDown(object owner)
        {
            if (!_pool._closed)
                return;

            // first, so that the shutdown does not wait for this run
            Dispose();
            throw Closed(owner);
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _ended, 1) == 0)
                _pool.EndUse(_entry);
        }
    }
}
