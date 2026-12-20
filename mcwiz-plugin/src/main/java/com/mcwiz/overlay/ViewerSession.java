package com.mcwiz.overlay;

import com.mcwiz.index.IndexStore;

import java.util.List;
import java.util.UUID;

/**
 * One viewer the server talks to, from its {@code HELLO} to its {@code BYE}: what it was last sent, and what it is
 * due next. Not thread-safe: it lives on the server thread, and the jobs it hands out run elsewhere and come back.
 *
 * <p>Snapshots: the server thread calls {@link #observe} every tick with where the player is, which says whether a
 * new snapshot is due (the player changed worlds, moved {@link #MOVE_BLOCKS} away from where the last one was made,
 * or it is time to check the index); {@link #start} hands out at most one job at a time, and {@link #finish} takes
 * its result. A result that something stronger was wanted for in the meantime is thrown away and the job asked
 * again, so that what a viewer gets never lags behind what it was due.
 *
 * <p>Masks: {@link #parts()} holds the keys asked for and the messages read for them.
 */
public final class ViewerSession {
    /** A new snapshot is made when the player is this far, horizontally, from where the last one was made. */
    public static final double MOVE_BLOCKS = 32.0;

    private final UUID player;
    private final PartQueue<List<byte[]>> parts = new PartQueue<>(PartQueue.DEFAULT_CAPACITY);
    private int radius;

    // Where and for what the last snapshot was asked.
    private String world;
    private int fallbackYMin;
    private double x;
    private double y;
    private double z;
    private int sequence;

    // What the viewer has.
    private Boolean worldKnown;
    private IndexStore.AreaFingerprint fingerprint;
    private long hash;
    private int rows;
    private boolean greeted;

    private SnapshotJob.Kind pending = SnapshotJob.Kind.ANNOUNCE;
    private SnapshotJob.Kind inFlight;
    private long nextRefresh;

    /** A new session owes the viewer a WELCOME and a snapshot. */
    public ViewerSession(UUID player, int radius) {
        this.player = player;
        this.radius = Math.max(radius, 0);
    }

    public UUID player() {
        return player;
    }

    public int radius() {
        return radius;
    }

    public PartQueue<List<byte[]>> parts() {
        return parts;
    }

    /** The viewer said HELLO again, with this radius: it gets a WELCOME and a new snapshot. */
    public void hello(int radius) {
        this.radius = Math.max(radius, 0);
        want(SnapshotJob.Kind.ANNOUNCE);
    }

    /** Whether a WELCOME is on its way: a HELLO repeated meanwhile with the same radius needs no answer of its own. */
    public boolean greeting() {
        return pending == SnapshotJob.Kind.ANNOUNCE || inFlight == SnapshotJob.Kind.ANNOUNCE;
    }

    public void want(SnapshotJob.Kind kind) {
        pending = pending.max(kind);
    }

    /**
     * Where the player is now. Wants a WELCOME and a snapshot after a change of worlds, a snapshot after a move
     * of {@link #MOVE_BLOCKS} from where the last one was made, and a check of the index once {@code tick} reaches
     * the time for it.
     */
    public void observe(String world, double x, double z, long tick) {
        if (this.world == null || !this.world.equals(world)) {
            want(SnapshotJob.Kind.ANNOUNCE);
        } else {
            double dx = x - this.x;
            double dz = z - this.z;
            if (dx * dx + dz * dz >= MOVE_BLOCKS * MOVE_BLOCKS) {
                want(SnapshotJob.Kind.SNAPSHOT);
            } else if (tick >= nextRefresh) {
                want(SnapshotJob.Kind.REFRESH);
            }
        }
    }

    /**
     * The next snapshot job, or null when one is out or none is due. A refresh checks the area of the last
     * snapshot; anything else is made around the given position. The next refresh is due {@code refreshTicks}
     * after this one.
     */
    public SnapshotJob.Request start(String world, int fallbackYMin, double x, double y, double z, long tick,
                                     int refreshTicks, OverlaySettings settings) {
        if (inFlight != null || pending == SnapshotJob.Kind.NONE) {
            return null;
        }
        SnapshotJob.Kind kind = pending;
        pending = SnapshotJob.Kind.NONE;
        inFlight = kind;
        if (kind != SnapshotJob.Kind.REFRESH || this.world == null) {
            this.world = world;
            this.fallbackYMin = fallbackYMin;
            this.x = x;
            this.y = y;
            this.z = z;
        }
        nextRefresh = tick + Math.max(refreshTicks, 1);
        int radius = Math.min(this.radius, settings.maxRadius());
        return new SnapshotJob.Request(++sequence, kind, this.world, this.fallbackYMin, this.x, this.y, this.z,
                radius, settings, worldKnown, fingerprint, hash);
    }

    /**
     * The job handed out last came back. Returns whether its messages are to be sent: not when a new snapshot or a
     * WELCOME was wanted meanwhile, in which case it is asked again, at least as strong as it was.
     */
    public boolean finish(SnapshotJob.Result result) {
        SnapshotJob.Kind done = inFlight == null ? SnapshotJob.Kind.NONE : inFlight;
        inFlight = null;
        if (pending.compareTo(SnapshotJob.Kind.SNAPSHOT) >= 0) {
            pending = pending.max(done);
            return false;
        }
        // A check of the index wanted meanwhile is answered by this result.
        pending = SnapshotJob.Kind.NONE;
        if (result.worldKnown() != null) {
            worldKnown = result.worldKnown();
        }
        fingerprint = result.fingerprint();
        if (result.sent()) {
            hash = result.hash();
            rows = result.rows();
            greeted |= result.kind() == SnapshotJob.Kind.ANNOUNCE;
        }
        return result.sent();
    }

    /** A job that was handed out will not come back. */
    public void lost() {
        if (inFlight != null) {
            want(inFlight);
            inFlight = null;
        }
    }

    public boolean isBusy() {
        return inFlight != null;
    }

    /** Whether the viewer has had its WELCOME. */
    public boolean isGreeted() {
        return greeted;
    }

    /** The world of the last snapshot asked for, null before the first. */
    public String world() {
        return world;
    }

    /** How many rows the last snapshot sent held. */
    public int rows() {
        return rows;
    }
}
