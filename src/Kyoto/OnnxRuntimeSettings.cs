namespace Kyoto;

/// <summary>
/// Process-wide settings for the ONNX Runtime sessions Kyoto creates. A setting applies to models
/// loaded after it is set; a model that is already loaded (and shared through the session pool) keeps
/// the settings it was created with.
/// </summary>
public static class OnnxRuntimeSettings
{
    private static int? _intraOpNumThreads;

    /// <summary>
    /// Number of threads one inference call may use. <see langword="null"/> (the default) leaves the
    /// choice to ONNX Runtime, which uses every core for a single call - the fastest setting for one
    /// caller at a time. A service that runs many inference calls in parallel is usually better off
    /// with a small number here, so that concurrent calls do not all compete for all cores.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is less than 1.</exception>
    public static int? IntraOpNumThreads
    {
        get => _intraOpNumThreads;
        set
        {
            if (value is { } threads)
                ArgumentOutOfRangeException.ThrowIfLessThan(threads, 1);

            _intraOpNumThreads = value;
        }
    }
}
