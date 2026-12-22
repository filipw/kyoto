using FluentAssertions;
using Xunit;

namespace Kyoto.Tests;

/// <summary>
/// CI-safe tests for the reference-counted pool behind every <c>*ModelSession.Acquire</c>: one shared
/// resource per key, released exactly once per lease whatever the callers do.
/// </summary>
public class RefCountedSessionPoolTests
{
    private sealed class Resource : IDisposable
    {
        public int DisposeCount { get; private set; }

        public void Dispose() => DisposeCount++;
    }

    [Fact]
    public void ShouldShareOneResource_AndDisposeItWithTheLastLease()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var created = 0;

        var first = pool.Acquire("model", () => { created++; return new Resource(); });
        var second = pool.Acquire("model", () => { created++; return new Resource(); });
        var resource = first.GetResource(this);

        created.Should().Be(1);
        second.GetResource(this).Should().BeSameAs(resource);
        pool.ActiveCount.Should().Be(1);

        first.Dispose();
        resource.DisposeCount.Should().Be(0, "another lease is still open");
        pool.ActiveCount.Should().Be(1);

        second.Dispose();
        resource.DisposeCount.Should().Be(1);
        pool.ActiveCount.Should().Be(0);
    }

    [Fact]
    public void ShouldReleaseOnlyOnce_WhenALeaseIsDisposedRepeatedly()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var first = pool.Acquire("model", () => new Resource());
        var second = pool.Acquire("model", () => new Resource());
        var resource = second.GetResource(this);

        first.Dispose();
        first.Dispose();
        first.Dispose();

        resource.DisposeCount.Should().Be(0, "disposing one lease twice must not release the other holder's reference");
        second.GetResource(this).Should().BeSameAs(resource);
    }

    [Fact]
    public void ShouldNotReleaseANewerResource_WhenAStaleLeaseIsDisposedAgain()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var stale = pool.Acquire("model", () => new Resource());
        stale.Dispose();

        var fresh = pool.Acquire("model", () => new Resource());
        var resource = fresh.GetResource(this);
        stale.Dispose();

        resource.DisposeCount.Should().Be(0);
        pool.ActiveCount.Should().Be(1);
    }

    [Fact]
    public void ShouldThrowObjectDisposed_WhenTheResourceIsRequestedFromADisposedLease()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var lease = pool.Acquire("model", () => new Resource());
        lease.Dispose();

        var act = () => lease.GetResource(this);

        act.Should().Throw<ObjectDisposedException>();
    }

    [Fact]
    public void ShouldKeepTheResource_UntilTheRunInProgressIsOver()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var lease = pool.Acquire("model", () => new Resource());

        var usage = lease.Use(this);
        lease.Dispose();

        usage.Resource.DisposeCount.Should().Be(0, "freeing a native session while it runs crashes the process");
        pool.ActiveCount.Should().Be(1);
        var act = () => lease.Use(this);
        act.Should().Throw<ObjectDisposedException>("a new run must not start on a disposed lease");

        usage.Dispose();
        usage.Resource.DisposeCount.Should().Be(1);
        pool.ActiveCount.Should().Be(0);
    }

    [Fact]
    public async Task Close_ShouldWaitForTheRunInProgress()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var lease = pool.Acquire("model", () => new Resource());
        var usage = lease.Use(this);

        var close = Task.Run(() => pool.Close(TimeSpan.FromSeconds(30)));
        await Task.Delay(200);
        usage.Resource.DisposeCount.Should().Be(0);
        close.IsCompleted.Should().BeFalse();

        usage.Dispose();
        (await close.WaitAsync(TimeSpan.FromSeconds(10))).Should().BeTrue();
        usage.Resource.DisposeCount.Should().Be(1);

        lease.Dispose();
        usage.Resource.DisposeCount.Should().Be(1);
        var use = () => lease.Use(this);
        use.Should().Throw<ObjectDisposedException>();
        var acquire = () => pool.Acquire("model", () => new Resource());
        acquire.Should().Throw<ObjectDisposedException>();
    }

    [Fact]
    public void Close_ShouldLeaveAResourceAlone_WhenItsRunDoesNotEnd()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var busy = pool.Acquire("busy", () => new Resource()).Use(this);
        var idle = pool.Acquire("idle", () => new Resource()).GetResource(this);

        pool.Close(TimeSpan.FromMilliseconds(20)).Should().BeFalse();

        busy.Resource.DisposeCount.Should().Be(0);
        idle.DisposeCount.Should().Be(1);
    }

    [Fact]
    public void ShouldNeverRunADisposedResource_UnderConcurrentUseAndDispose()
    {
        var pool = new RefCountedSessionPool<string, Resource>();

        Parallel.For(0, 2000, _ =>
        {
            var lease = pool.Acquire("model", () => new Resource());
            Parallel.Invoke(lease.Dispose, () =>
            {
                try
                {
                    using var usage = lease.Use(this);
                    usage.Resource.DisposeCount.Should().Be(0);
                    Thread.Yield();
                    usage.Resource.DisposeCount.Should().Be(0);
                }
                catch (ObjectDisposedException)
                {
                    // disposed before the run began
                }
            });
        });

        pool.ActiveCount.Should().Be(0);
    }

    [Fact]
    public async Task ALoadInProgress_ShouldNotHoldUpOtherResources()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var lease = pool.Acquire("loaded", () => new Resource());
        using var loading = new ManualResetEventSlim();
        using var finish = new ManualResetEventSlim();

        var load = Task.Run(() => pool.Acquire("slow", () =>
        {
            loading.Set();
            finish.Wait();
            return new Resource();
        }));
        loading.Wait();

        // would deadlock if the load held the pool's lock
        await Task.Run(() => lease.Use(this).Dispose()).WaitAsync(TimeSpan.FromSeconds(10));

        // closing waits for the load too, and then frees what it loaded
        pool.Close(TimeSpan.FromMilliseconds(20)).Should().BeFalse();
        finish.Set();
        var slow = (await load.WaitAsync(TimeSpan.FromSeconds(10))).GetResource(this);
        pool.Close(TimeSpan.FromSeconds(10)).Should().BeTrue();
        slow.DisposeCount.Should().Be(1);
    }

    [Fact]
    public async Task ConcurrentAcquires_ShouldLoadOnce_AndAllSeeAFailure()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var loads = 0;
        Resource Load()
        {
            Interlocked.Increment(ref loads);
            Thread.Sleep(50);
            return new Resource();
        }

        var leases = await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => Task.Run(() => pool.Acquire("model", Load))));
        loads.Should().Be(1);
        leases.Select(l => l.GetResource(this)).Distinct().Should().ContainSingle();
        foreach (var lease in leases)
            lease.Dispose();
        pool.ActiveCount.Should().Be(0);

        var failures = await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => Task.Run(() =>
            Record.Exception(() => pool.Acquire("model", () => throw new InvalidDataException("bad model"))))));
        failures.Should().OnlyContain(e => e is InvalidDataException);
        pool.ActiveCount.Should().Be(0);
        pool.Acquire("model", Load).GetResource(this).DisposeCount.Should().Be(0, "the next caller loads it anew");
    }

    [Fact]
    public void ARunThatStopsAtShutdown_ShouldGiveUpItsReferenceOnce()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var usage = pool.Acquire("model", () => new Resource()).Use(this);
        pool.Close(TimeSpan.Zero).Should().BeFalse();

        Closing(usage).Should().BeTrue();
        usage.Dispose();

        pool.Close(TimeSpan.Zero).Should().BeTrue();
        usage.Resource.DisposeCount.Should().Be(1);
    }

    private bool Closing(RefCountedSessionPool<string, Resource>.Usage usage)
    {
        try
        {
            usage.ThrowIfShuttingDown(this);
            return false;
        }
        catch (ObjectDisposedException)
        {
            return true;
        }
    }

    [Fact]
    public void ShouldCacheNothing_WhenTheFactoryThrows()
    {
        var pool = new RefCountedSessionPool<string, Resource>();

        var act = () => pool.Acquire("model", () => throw new InvalidOperationException("bad model"));

        act.Should().Throw<InvalidOperationException>();
        pool.ActiveCount.Should().Be(0);
        pool.Acquire("model", () => new Resource()).GetResource(this).Should().NotBeNull();
    }

    [Fact]
    public void ShouldReleaseExactlyOnce_UnderConcurrentAcquireAndDispose()
    {
        var pool = new RefCountedSessionPool<string, Resource>();
        var resources = new System.Collections.Concurrent.ConcurrentBag<Resource>();

        Parallel.For(0, 2000, _ =>
        {
            var lease = pool.Acquire("model", () =>
            {
                var resource = new Resource();
                resources.Add(resource);
                return resource;
            });
            lease.GetResource(this).DisposeCount.Should().Be(0, "a leased resource is never a disposed one");
            lease.Dispose();
            lease.Dispose();
        });

        pool.ActiveCount.Should().Be(0);
        resources.Should().OnlyContain(r => r.DisposeCount == 1);
    }
}
