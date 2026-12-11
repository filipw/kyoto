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
        public required TResource Resource { get; init; }
        public int RefCount { get; set; }
        public bool Released { get; set; }
    }

    private readonly Dictionary<TKey, Entry> _cache = [];
    private readonly object _lock = new();

    public RefCountedSessionPool()
    {
        // release this pool's native sessions during managed shutdown, before ONNX Runtime's native
        // atexit destructors run. the coordinator disposes the shared OrtEnv last (see OnnxRuntimeShutdown).
        OnnxRuntimeShutdown.RegisterSessionDisposer(DisposeAll);
    }

    private void DisposeAll()
    {
        lock (_lock)
        {
            foreach (var entry in _cache.Values)
            {
                entry.Released = true;
                entry.Resource.Dispose();
            }

            _cache.Clear();
        }
    }

    /// <summary>
    /// Returns a lease on the shared resource for <paramref name="key"/>, building the resource with
    /// <paramref name="factory"/> on first use. Dispose the lease to release the reference. If the
    /// factory throws, nothing is cached and the exception propagates.
    /// </summary>
    public Lease Acquire(TKey key, Func<TResource> factory)
    {
        lock (_lock)
        {
            if (!_cache.TryGetValue(key, out var entry))
            {
                entry = new Entry { Key = key, Resource = factory() };
                _cache[key] = entry;
            }

            entry.RefCount++;
            return new Lease(this, entry);
        }
    }

    private void Release(Entry entry)
    {
        lock (_lock)
        {
            // already freed by the shutdown hook
            if (entry.Released)
                return;

            entry.RefCount--;
            if (entry.RefCount > 0)
                return;

            entry.Released = true;
            if (_cache.TryGetValue(entry.Key, out var current) && ReferenceEquals(current, entry))
                _cache.Remove(entry.Key);

            entry.Resource.Dispose();
        }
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

        /// <summary>The shared resource.</summary>
        /// <exception cref="ObjectDisposedException">The lease has been disposed.</exception>
        public TResource GetResource(object owner)
        {
            ObjectDisposedException.ThrowIf(IsDisposed, owner);
            return _entry.Resource;
        }

        /// <summary>Releases this holder's reference; the pool frees the resource when the last one goes.</summary>
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
                _pool.Release(_entry);
        }
    }
}
