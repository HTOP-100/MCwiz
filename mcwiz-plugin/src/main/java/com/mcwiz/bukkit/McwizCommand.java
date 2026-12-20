package com.mcwiz.bukkit;

import com.mcwiz.index.IndexObject;
import com.mcwiz.index.IndexStore;
import com.mcwiz.query.LookupParser;
import com.mcwiz.query.LookupQuery;
import com.mcwiz.query.LookupSql;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.event.ClickEvent;
import net.kyori.adventure.text.event.HoverEvent;
import org.bukkit.Location;
import org.bukkit.World;
import org.bukkit.command.Command;
import org.bukkit.command.CommandExecutor;
import org.bukkit.command.CommandSender;
import org.bukkit.command.TabCompleter;
import org.bukkit.entity.Player;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * {@code /mcwiz}: the commands, modelled on CoreProtect's so that an admin who knows
 * {@code /co lookup r:20 t:1d} can guess {@code /mcwiz lookup r:200 min:500 b:#redstone}.
 */
final class McwizCommand implements CommandExecutor, TabCompleter {
    private static final List<String> SUBCOMMANDS =
            List.of("lookup", "near", "info", "tp", "show", "inspect", "scan", "status", "reload", "help");
    private static final List<String> LOOKUP_KEYS =
            List.of("r:", "w:", "min:", "max:", "y:", "b:", "e:", "t:", "u:", "sort:", "#count", "#all", "#global");

    private final McwizPlugin plugin;
    /** The last lookup of each sender, so that a bare page number continues it. */
    private final Map<String, LookupQuery> lastLookup = new ConcurrentHashMap<>();

    McwizCommand(McwizPlugin plugin) {
        this.plugin = plugin;
    }

    @Override
    public boolean onCommand(CommandSender sender, Command command, String label, String[] args) {
        if (args.length == 0) {
            help(sender, new String[0]);
            return true;
        }
        String[] rest = Arrays.copyOfRange(args, 1, args.length);
        switch (args[0].toLowerCase(Locale.ROOT)) {
            case "help":
            case "?":
                help(sender, rest);
                break;
            case "lookup":
            case "l":
                if (allowed(sender, "mcwiz.lookup")) {
                    lookup(sender, rest);
                }
                break;
            case "near":
                if (allowed(sender, "mcwiz.lookup")) {
                    near(sender, rest);
                }
                break;
            case "info":
                if (allowed(sender, "mcwiz.lookup")) {
                    info(sender, rest);
                }
                break;
            case "tp":
            case "teleport":
                if (allowed(sender, "mcwiz.teleport")) {
                    teleport(sender, rest);
                }
                break;
            case "show":
                if (allowed(sender, "mcwiz.lookup")) {
                    show(sender, rest);
                }
                break;
            case "inspect":
            case "i":
                if (allowed(sender, "mcwiz.lookup")) {
                    inspect(sender);
                }
                break;
            case "status":
                if (allowed(sender, "mcwiz.lookup")) {
                    status(sender);
                }
                break;
            case "scan":
                if (allowed(sender, "mcwiz.scan")) {
                    scan(sender, rest);
                }
                break;
            case "reload":
                if (allowed(sender, "mcwiz.admin")) {
                    plugin.reloadConfig();
                    plugin.openIndex();
                    sender.sendMessage(Messages.info("Config read again; the index is being reopened."));
                }
                break;
            default:
                sender.sendMessage(Messages.error("Unknown command '" + args[0] + "'. Try /mcwiz help"));
        }
        return true;
    }

    private static boolean allowed(CommandSender sender, String permission) {
        if (sender.hasPermission(permission)) {
            return true;
        }
        sender.sendMessage(Messages.error("You do not have permission for that."));
        return false;
    }

    private void help(CommandSender sender, String[] args) {
        if (args.length > 0 && args[0].toLowerCase(Locale.ROOT).startsWith("l")) {
            sender.sendMessage(Messages.header("MCwiz Lookup Parameters"));
            String[][] lines = {
                    {"r:<blocks>", "within this distance of you; r:#global for every world"},
                    {"w:<world>", "another world than the one you are in"},
                    {"min:<n> max:<n>", "size in blocks (also size:100..5000)"},
                    {"y:<a>..<b>", "height of the build's centre (also y:>100, y:<0)"},
                    {"b:<block,...>", "holds one of these blocks; #redstone, #storage, *brick* work too"},
                    {"e:<block,...>", "holds none of these blocks"},
                    {"t:<time>", "changed within this time: 12h, 7d, 2w3d"},
                    {"u:<player,...>", "built by one of these players (needs a block log)"},
                    {"sort:<how>", "size (largest first), dist, new, old, id; add :asc or :desc"},
                    {"#count #all", "only count; include builds under the default size"},
            };
            for (String[] line : lines) {
                sender.sendMessage(Messages.pair(line[0], line[1]));
            }
            sender.sendMessage(Messages.pair("Example", "/mcwiz lookup r:300 min:500 b:#redstone y:<40"));
            return;
        }
        sender.sendMessage(Messages.header("MCwiz Help"));
        String[][] lines = {
                {"/mcwiz lookup <params>", "list builds; /mcwiz help lookup for the parameters"},
                {"/mcwiz near [radius]", "builds around you, nearest first"},
                {"/mcwiz inspect", "toggle the inspector: click a block to see its build"},
                {"/mcwiz info <id>", "everything known about a build"},
                {"/mcwiz tp <id>", "teleport to a build"},
                {"/mcwiz show <id>|off", "draw the blocks of a build"},
                {"/mcwiz scan", "what the scanner is doing; here [radius], at <x> <z> [radius], world [off], pause, resume"},
                {"/mcwiz status", "what has been scanned"},
                {"/mcwiz reload", "read the config and the index again"},
        };
        for (String[] line : lines) {
            sender.sendMessage(Messages.pair(line[0], line[1]));
        }
    }

    private void near(CommandSender sender, String[] args) {
        int defaultRadius = plugin.getConfig().getInt("lookup.near-radius", 64);
        lookup(sender, nearArgs(args, defaultRadius));
    }

    /**
     * Expands {@code /mcwiz near [radius] [params...]} into {@code lookup} parameters, applying
     * {@code r:<radius>} and {@code sort:dist} only as defaults so explicit user parameters win.
     */
    static String[] nearArgs(String[] args, int defaultRadius) {
        List<String> params = new ArrayList<>();
        int radius = defaultRadius;
        boolean bareRadiusTaken = false;
        boolean hasRadius = false;
        boolean hasGlobal = false;
        boolean hasSort = false;
        for (String arg : args) {
            if (arg.matches("\\d+") && params.isEmpty() && !bareRadiusTaken) {
                radius = Integer.parseInt(arg);
                bareRadiusTaken = true;
            } else {
                String lower = arg.toLowerCase(Locale.ROOT);
                if (lower.startsWith("r:") || lower.startsWith("radius:")) {
                    hasRadius = true;
                    String val = lower.substring(lower.indexOf(':') + 1);
                    if (val.equals("#global") || val.equals("global")) {
                        hasGlobal = true;
                    }
                } else if (lower.equals("#global")) {
                    hasGlobal = true;
                } else if (lower.startsWith("sort:")) {
                    hasSort = true;
                }
                params.add(arg);
            }
        }
        if (!hasSort && !hasGlobal) {
            params.add(0, "sort:dist");
        }
        if (!hasRadius && !hasGlobal) {
            params.add(0, "r:" + radius);
        }
        return params.toArray(new String[0]);
    }

    private void lookup(CommandSender sender, String[] args) {
        LookupQuery query;
        LookupQuery previous = lastLookup.get(sender.getName());
        if (args.length == 1 && args[0].matches("\\d+") && previous != null) {
            // A bare number turns the page of the lookup before.
            query = previous;
            query.page = Math.max(Integer.parseInt(args[0]), 1);
        } else {
            try {
                query = LookupParser.parse(args);
            } catch (LookupParser.ParseException e) {
                sender.sendMessage(Messages.error(e.getMessage()));
                return;
            }
            lastLookup.put(sender.getName(), query);
        }
        runLookup(sender, query);
    }

    private record LookupResult(int total, List<IndexObject> objects, List<List<IndexStore.MaterialShare>> materials,
                                List<String> otherBlocks) {
    }

    private void runLookup(CommandSender sender, LookupQuery query) {
        Player player = sender instanceof Player ? (Player) sender : null;
        // The console stands nowhere; it is taken to mean the server's main world.
        String senderWorld = player != null ? player.getWorld().getName()
                : (plugin.getServer().getWorlds().isEmpty() ? null : plugin.getServer().getWorlds().get(0).getName());
        Double x = player == null ? null : player.getLocation().getX();
        Double z = player == null ? null : player.getLocation().getZ();
        int pageSize = Math.max(plugin.getConfig().getInt("lookup.page-size", 8), 1);
        int defaultMin = Math.max(plugin.getConfig().getInt("lookup.default-min-blocks", 32), 0);
        long now = System.currentTimeMillis() / 1000;
        boolean elsewhere = query.world != null && !query.world.equals(senderWorld);

        plugin.ask(sender, index -> {
            LookupSql.Scope scope = new LookupSql.Scope();
            scope.now = now;
            scope.defaultMinBlocks = defaultMin;
            String worldName = query.world != null ? query.world : senderWorld;
            if (!query.global) {
                if (worldName == null) {
                    throw new IllegalArgumentException("Name a world with w:<world>, or use r:#global.");
                }
                scope.worldId = index.worldId(worldName);
                if (scope.worldId == null) {
                    throw new IllegalArgumentException("The index holds nothing for the world '" + worldName + "'.");
                }
                // A place only means something in the world it is in.
                if (!elsewhere) {
                    scope.x = x;
                    scope.z = z;
                }
            }
            List<String> otherBlocks = new ArrayList<>();
            Map<String, Integer> materialIds = index.materialIds();
            scope.include = query.include.isEmpty() ? null : resolve(query.include, materialIds, otherBlocks);
            scope.exclude = query.exclude.isEmpty() ? null : resolve(query.exclude, materialIds, otherBlocks);
            if (!query.users.isEmpty() && !index.hasAuthors()) {
                throw new IllegalArgumentException(
                        "No builder is known for any build yet. u: needs a block log such as CoreProtect.");
            }
            LookupSql sql = LookupSql.build(query, scope);
            int total = index.countObjects(sql);
            if (query.countOnly || total == 0) {
                return new LookupResult(total, List.of(), List.of(), otherBlocks);
            }
            int pages = (total + pageSize - 1) / pageSize;
            int page = Math.min(query.page, pages);
            List<IndexObject> objects = index.lookup(sql, pageSize, (page - 1) * pageSize);
            List<List<IndexStore.MaterialShare>> materials = new ArrayList<>();
            for (IndexObject object : objects) {
                materials.add(index.materials(object.id(), 3));
            }
            return new LookupResult(total, objects, materials, otherBlocks);
        }, result -> {
            sender.sendMessage(Messages.header("MCwiz Lookup"));
            String asked = query.describe();
            for (String block : result.otherBlocks()) {
                sender.sendMessage(Messages.pair("Note", "the detector does not tell '" + block
                        + "' apart from other blocks no world generates; it was counted with them"));
            }
            if (result.total() == 0) {
                sender.sendMessage(Component.text("No builds found" + (asked.isEmpty() ? "." : " for " + asked + "."),
                        Messages.VALUE));
                return;
            }
            sender.sendMessage(Component.text(result.total() + (result.total() == 1 ? " build" : " builds")
                    + (asked.isEmpty() ? "" : " for " + asked), Messages.LABEL));
            if (query.countOnly) {
                return;
            }
            for (int i = 0; i < result.objects().size(); i++) {
                IndexObject object = result.objects().get(i);
                Double distance = player != null && object.world().equals(senderWorld)
                        ? object.distanceTo(x, z) : null;
                sender.sendMessage(Messages.objectLine(object, result.materials().get(i), distance, query.global));
            }
            int pages = (result.total() + pageSize - 1) / pageSize;
            if (pages > 1) {
                sender.sendMessage(Messages.pager(Math.min(query.page, pages), pages, "/mcwiz l"));
            }
        });
    }

    /** Material ids of typed block names; names the index lumps under "other" are noted for the sender. */
    private Set<Integer> resolve(List<String> names, Map<String, Integer> materialIds, List<String> otherBlocks) {
        Set<Integer> ids = new HashSet<>();
        for (String name : names) {
            for (String material : plugin.materials().resolve(name, materialIds.keySet())) {
                if (material.equals("<other>") && !name.contains("*") && !name.startsWith("#")) {
                    otherBlocks.add(name);
                }
                Integer id = materialIds.get(material);
                if (id != null) {
                    ids.add(id);
                }
            }
        }
        return ids;
    }

    private static Long objectId(CommandSender sender, String[] args, String usage) {
        if (args.length == 0) {
            sender.sendMessage(Messages.error("Usage: " + usage));
            return null;
        }
        try {
            return Long.parseLong(args[0].startsWith("#") ? args[0].substring(1) : args[0]);
        } catch (NumberFormatException e) {
            sender.sendMessage(Messages.error("'" + args[0] + "' is not a build id. Ids are the #numbers of a lookup."));
            return null;
        }
    }

    private record Details(IndexObject object, List<IndexStore.MaterialShare> materials, List<IndexStore.Author> authors) {
    }

    private void info(CommandSender sender, String[] args) {
        Long id = objectId(sender, args, "/mcwiz info <id>");
        if (id == null) {
            return;
        }
        plugin.ask(sender, index -> {
            IndexObject object = index.object(id);
            if (object == null) {
                throw new IllegalArgumentException("There is no build #" + id + ".");
            }
            return new Details(object, index.materials(id, 10), index.authors(id, 6));
        }, details -> {
            IndexObject object = details.object();
            long now = System.currentTimeMillis() / 1000;
            sender.sendMessage(Messages.header("MCwiz Build #" + object.id()));
            sender.sendMessage(Messages.pair("Size", Messages.blocks(object.voxels()) + ", "
                    + object.sizeX() + " x " + object.sizeY() + " x " + object.sizeZ()));
            sender.sendMessage(Messages.pair("Place", object.world() + " x" + object.minX() + ".." + object.maxX()
                    + " y" + object.minY() + ".." + object.maxY() + " z" + object.minZ() + ".." + object.maxZ()));
            sender.sendMessage(Messages.pair("Blocks", Messages.materials(details.materials(), object.voxels(), 10)));
            if (details.authors().isEmpty()) {
                sender.sendMessage(Messages.pair("Built by", plugin.blockLog() == null
                        ? "unknown (the server has no block log)" : "not looked up yet"));
            } else {
                // The blocks without a known placer are counted under a name of their own.
                StringBuilder builders = new StringBuilder();
                int counted = 0, unknown = 0;
                for (IndexStore.Author author : details.authors()) {
                    counted += author.blocks();
                }
                for (IndexStore.Author author : details.authors()) {
                    if (author.user().equals(IndexStore.UNKNOWN_AUTHOR)) {
                        unknown = author.blocks();
                        continue;
                    }
                    builders.append(builders.length() == 0 ? "" : ", ").append(author.user()).append(' ')
                            .append(Math.round(100.0 * author.blocks() / Math.max(counted, 1))).append('%');
                }
                if (unknown > 0 || builders.length() == 0) {
                    builders.append(builders.length() == 0 ? "unknown: the block log has nothing on these blocks"
                            : ", unknown " + Math.round(100.0 * unknown / Math.max(counted, 1)) + "%");
                }
                sender.sendMessage(Messages.pair("Built by", builders.toString()));
            }
            sender.sendMessage(Messages.pair("First seen", Messages.ago(now, object.firstSeen())
                    + ", last changed " + Messages.ago(now, object.updatedAt())));
            sender.sendMessage(Component.text("[teleport]", Messages.ACCENT)
                    .clickEvent(ClickEvent.runCommand("/mcwiz tp " + object.id()))
                    .hoverEvent(HoverEvent.showText(Component.text("/mcwiz tp " + object.id())))
                    .append(Component.text("  "))
                    .append(Component.text("[show blocks]", Messages.ACCENT)
                            .clickEvent(ClickEvent.runCommand("/mcwiz show " + object.id()))
                            .hoverEvent(HoverEvent.showText(Component.text("/mcwiz show " + object.id())))));
        });
    }

    private void teleport(CommandSender sender, String[] args) {
        if (!(sender instanceof Player)) {
            sender.sendMessage(Messages.error("Only a player can teleport."));
            return;
        }
        Player player = (Player) sender;
        Long id = objectId(sender, args, "/mcwiz tp <id>");
        if (id == null) {
            return;
        }
        plugin.ask(sender, index -> {
            IndexObject object = index.object(id);
            if (object == null) {
                throw new IllegalArgumentException("There is no build #" + id + ".");
            }
            return object;
        }, object -> {
            World world = plugin.getServer().getWorld(object.world());
            if (world == null) {
                player.sendMessage(Messages.error("The world '" + object.world() + "' is not loaded on this server."));
                return;
            }
            int x = (int) Math.floor(object.centreX());
            int z = (int) Math.floor(object.centreZ());
            // The chunk is loaded off the server thread; the answer comes back on it.
            world.getChunkAtAsync(x >> 4, z >> 4).thenAccept(chunk -> {
                if (!player.isOnline()) {
                    return;
                }
                int y = standingHeight(world, x, z, object);
                Location target = new Location(world, x + 0.5, y, z + 0.5,
                        player.getLocation().getYaw(), player.getLocation().getPitch());
                player.teleportAsync(target);
                player.sendMessage(Messages.info("Build #" + object.id() + ", " + Messages.blocks(object.voxels())
                        + ". /mcwiz show " + object.id() + " draws it."));
            });
        });
    }

    /**
     * Where to stand at a build: on the ground above its centre when the build reaches the
     * surface, else in the first free space at or above its centre, which for a base underground
     * is one of its rooms.
     */
    private static int standingHeight(World world, int x, int z, IndexObject object) {
        int surface = world.getHighestBlockYAt(x, z) + 1;
        if (surface <= object.maxY() + 2) {
            return surface;
        }
        int from = Math.max((int) Math.floor(object.centreY()), world.getMinHeight() + 1);
        int to = Math.min(object.maxY() + 2, world.getMaxHeight() - 2);
        for (int y = from; y <= to; y++) {
            if (world.getBlockAt(x, y, z).isPassable() && world.getBlockAt(x, y + 1, z).isPassable()
                    && !world.getBlockAt(x, y - 1, z).isPassable()) {
                return y;
            }
        }
        return surface;
    }

    private void show(CommandSender sender, String[] args) {
        if (!(sender instanceof Player)) {
            sender.sendMessage(Messages.error("Only a player can see the particles."));
            return;
        }
        Player player = (Player) sender;
        if (args.length > 0 && args[0].equalsIgnoreCase("off")) {
            player.sendMessage(Messages.info(plugin.highlighter().stop(player) ? "No longer drawing."
                    : "Nothing was being drawn."));
            return;
        }
        if (!plugin.highlighter().available()) {
            player.sendMessage(Messages.error("This server version has none of the particles MCwiz draws with."));
            return;
        }
        Long id = objectId(sender, args, "/mcwiz show <id> | off");
        if (id == null) {
            return;
        }
        plugin.ask(sender, index -> {
            IndexObject object = index.object(id);
            if (object == null) {
                throw new IllegalArgumentException("There is no build #" + id + ".");
            }
            return Highlighter.surfaceOf(object.world(), id, index.parts(id), index.yMin(object.worldId()));
        }, surface -> {
            if (!player.isOnline()) {
                return;
            }
            plugin.highlighter().show(player, surface);
            int seconds = plugin.getConfig().getInt("show.seconds", 30);
            player.sendMessage(Messages.info("Drawing build #" + id + " for " + seconds + " seconds: "
                    + String.format(Locale.ROOT, "%,d", surface.blocks) + " outer blocks, those within "
                    + plugin.getConfig().getInt("show.radius", 48) + " blocks of you. /mcwiz show off stops it."));
        });
    }

    private void inspect(CommandSender sender) {
        if (!(sender instanceof Player)) {
            sender.sendMessage(Messages.error("Only a player can inspect blocks."));
            return;
        }
        boolean on = plugin.inspector().toggle((Player) sender);
        sender.sendMessage(Messages.info(on ? "Inspector on. Click a block to see its build."
                : "Inspector off."));
    }

    /**
     * {@code /mcwiz scan}: what the scanner is doing, and asking it for more.
     * {@code here [radius]} and {@code at <x> <z> [radius] [world]} put the area at the head of its
     * list; {@code world [name]} has it read a whole world in the background, {@code world off}
     * stops that; {@code pause} and {@code resume} do what they say.
     */
    private void scan(CommandSender sender, String[] args) {
        ScanService scanner = plugin.scanner();
        if (scanner == null) {
            sender.sendMessage(Messages.error("Scanning is turned off in the config (scan.enabled)."));
            return;
        }
        String action = args.length == 0 ? "status" : args[0].toLowerCase(Locale.ROOT);
        try {
            switch (action) {
                case "status":
                    sender.sendMessage(Messages.header("MCwiz Scanner"));
                    for (String line : scanner.report()) {
                        sender.sendMessage(Component.text(line, Messages.VALUE));
                    }
                    return;
                case "pause":
                case "resume":
                    scanner.pause(action.equals("pause"));
                    sender.sendMessage(Messages.info(action.equals("pause")
                            ? "The scanner pauses after the tile it is on. Changes are still noted."
                            : "The scanner goes on."));
                    return;
                case "world": {
                    boolean on = !(args.length > 1 && args[1].equalsIgnoreCase("off"));
                    int nameAt = on ? 1 : 2;
                    String world = args.length > nameAt ? args[nameAt] : worldOf(sender);
                    if (!scanner.wholeWorld(world, on)) {
                        sender.sendMessage(Messages.error("The scanner does not look after a world '" + world + "'."));
                        return;
                    }
                    sender.sendMessage(Messages.info(on
                            ? "Reading the whole of " + world + " in the background, from the spawn outwards."
                            + " It goes on after a restart; /mcwiz scan shows how far it is."
                            : "No longer reading the whole of " + world + ". What was read stays."));
                    return;
                }
                case "here":
                case "at": {
                    int x, z, next;
                    String world = worldOf(sender);
                    if (action.equals("here")) {
                        if (!(sender instanceof Player)) {
                            sender.sendMessage(Messages.error("From the console, say where: /mcwiz scan at <x> <z> [radius] [world]"));
                            return;
                        }
                        x = ((Player) sender).getLocation().getBlockX();
                        z = ((Player) sender).getLocation().getBlockZ();
                        next = 1;
                    } else {
                        if (args.length < 3) {
                            sender.sendMessage(Messages.error("Usage: /mcwiz scan at <x> <z> [radius] [world]"));
                            return;
                        }
                        x = Integer.parseInt(args[1]);
                        z = Integer.parseInt(args[2]);
                        next = 3;
                    }
                    int radius = args.length > next ? Integer.parseInt(args[next]) : 0;
                    if (args.length > next + 1) {
                        world = args[next + 1];
                    }
                    int limit = plugin.getConfig().getInt("scan.max-request-radius", 512);
                    if (radius < 0 || radius > limit) {
                        sender.sendMessage(Messages.error("The radius can be 0 to " + limit + " blocks; for more, /mcwiz scan world."));
                        return;
                    }
                    int stacks = scanner.ask(world, x - radius, z - radius, x + radius, z + radius);
                    if (stacks < 0) {
                        sender.sendMessage(Messages.error("The scanner does not look after a world '" + world + "'."));
                        return;
                    }
                    sender.sendMessage(Messages.info("Reading " + stacks + (stacks == 1 ? " area" : " areas")
                            + " of 64 x 64 blocks around " + x + ", " + z + " next. /mcwiz scan shows the progress."));
                    return;
                }
                default:
                    sender.sendMessage(Messages.error("Unknown: /mcwiz scan " + action
                            + ". There is here, at, world, pause, resume."));
            }
        } catch (NumberFormatException e) {
            sender.sendMessage(Messages.error("That is not a whole number: " + e.getMessage().replace("For input string: ", "")));
        }
    }

    /** The world a command is about when it names none: the sender's, or the server's first. */
    private String worldOf(CommandSender sender) {
        return sender instanceof Player ? ((Player) sender).getWorld().getName()
                : plugin.getServer().getWorlds().get(0).getName();
    }

    private record Status(List<IndexStore.WorldStats> worlds, String file, boolean authors) {
    }

    private void status(CommandSender sender) {
        plugin.ask(sender, index -> new Status(index.worlds(), index.path().getFileName().toString(),
                index.hasAuthors()), status -> {
            sender.sendMessage(Messages.header("MCwiz Status"));
            sender.sendMessage(Messages.pair("Version", plugin.getDescription().getVersion()
                    + " on " + plugin.getServer().getBukkitVersion()));
            sender.sendMessage(Messages.pair("Index", status.file()));
            if (status.worlds().isEmpty()) {
                sender.sendMessage(Component.text("The index is empty: nothing has been scanned yet.", Messages.VALUE));
            }
            for (IndexStore.WorldStats world : status.worlds()) {
                // A column stack is 64 x 64 blocks; 64 of them make a region file.
                sender.sendMessage(Messages.pair(world.name(), String.format(Locale.ROOT,
                        "%,d builds (%,d blocks), %,d areas scanned, %,d waiting to be scanned again",
                        world.objects(), world.objectVoxels(), world.scannedColumns(), world.dirtyColumns())));
            }
            LogService blockLog = plugin.blockLog();
            sender.sendMessage(Messages.pair("Builders", blockLog != null ? blockLog.report()
                    : status.authors() ? "known for some builds" : "not known (the server has no block log)"));
            ScanService scanner = plugin.scanner();
            sender.sendMessage(Messages.pair("Scanner", scanner == null ? "turned off in the config"
                    : scanner.report().get(0) + "  (/mcwiz scan for more)"));
            OverlayService overlay = plugin.overlay();
            sender.sendMessage(Messages.pair("Overlay", overlay == null ? "turned off in the config" : overlay.report()));
        });
    }

    @Override
    public List<String> onTabComplete(CommandSender sender, Command command, String alias, String[] args) {
        if (args.length == 1) {
            return matching(SUBCOMMANDS, args[0]);
        }
        String sub = args[0].toLowerCase(Locale.ROOT);
        String typed = args[args.length - 1];
        if (sub.equals("scan")) {
            return args.length == 2 ? matching(List.of("here", "at", "world", "pause", "resume"), typed) : List.of();
        }
        if (sub.equals("lookup") || sub.equals("l") || sub.equals("near")) {
            int colon = typed.indexOf(':');
            if (colon < 0) {
                return matching(LOOKUP_KEYS, typed);
            }
            String key = typed.substring(0, colon + 1).toLowerCase(Locale.ROOT);
            String value = typed.substring(colon + 1);
            switch (key) {
                case "sort:":
                    return prefixed(key, List.of("size", "size:desc", "size:asc", "dist", "dist:desc", "new", "old", "id", "id:desc"), value);
                case "r:":
                    return prefixed(key, List.of("32", "64", "128", "256", "#global"), value);
                case "t:":
                    return prefixed(key, List.of("1h", "12h", "1d", "7d", "30d"), value);
                case "w:":
                    List<String> worlds = new ArrayList<>();
                    plugin.getServer().getWorlds().forEach(world -> worlds.add(world.getName()));
                    return prefixed(key, worlds, value);
                case "b:":
                case "e:":
                    // Complete the name after the last comma, keeping what was typed before it.
                    int comma = value.lastIndexOf(',');
                    String head = key + value.substring(0, comma + 1);
                    String last = value.substring(comma + 1);
                    List<String> names = new ArrayList<>();
                    plugin.materials().groupNames().forEach(group -> names.add("#" + group));
                    names.addAll(plugin.materials().knownNames());
                    List<String> found = prefixed(head, names, last);
                    return found.size() > 60 ? found.subList(0, 60) : found;
                default:
                    return List.of();
            }
        }
        if (sub.equals("help")) {
            return matching(List.of("lookup"), typed);
        }
        if (sub.equals("show")) {
            return matching(List.of("off"), typed);
        }
        return List.of();
    }

    private static List<String> matching(List<String> options, String typed) {
        return prefixed("", options, typed);
    }

    private static List<String> prefixed(String head, Iterable<String> options, String typed) {
        String lower = typed.toLowerCase(Locale.ROOT);
        List<String> found = new ArrayList<>();
        for (String option : options) {
            if (option.toLowerCase(Locale.ROOT).startsWith(lower)) {
                found.add(head + option);
            }
        }
        return found;
    }
}
