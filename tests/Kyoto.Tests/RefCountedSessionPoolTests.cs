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
