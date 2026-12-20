package com.mcwiz.query;

import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** A span of time written the CoreProtect way: {@code 7d}, {@code 2w3d}, {@code 12h}, {@code 1w,2d,6h}. */
public final class TimeSpan {
    private static final Pattern PART = Pattern.compile("(\\d+(?:\\.\\d+)?)([smhdw])");

    private TimeSpan() {
    }

    /**
     * Seconds of a time span.
     *
     * @throws IllegalArgumentException when the text is not made of numbers with the units s, m, h, d, w
     */
    public static long parseSeconds(String text) {
        String compact = text.toLowerCase().replace(",", "").replace(" ", "");
        if (compact.isEmpty()) {
            throw new IllegalArgumentException("empty time");
        }
        Matcher matcher = PART.matcher(compact);
        double seconds = 0;
        int end = 0;
        while (matcher.find()) {
            if (matcher.start() != end) {
                break;
            }
            seconds += Double.parseDouble(matcher.group(1)) * unitSeconds(matcher.group(2).charAt(0));
            end = matcher.end();
        }
        if (end != compact.length()) {
            throw new IllegalArgumentException("time must look like 7d, 12h or 2w3d, not '" + text + "'");
        }
        return Math.round(seconds);
    }

    private static long unitSeconds(char unit) {
        switch (unit) {
            case 's':
                return 1;
            case 'm':
                return 60;
            case 'h':
                return 3600;
            case 'd':
                return 86400;
            default:
                return 604800;
        }
    }

    /** {@code 3d 4h}, {@code 12m}: the two largest units of a span, for messages. */
    public static String describe(long seconds) {
        if (seconds < 60) {
            return seconds + "s";
        }
        long[] sizes = {604800, 86400, 3600, 60};
        String[] names = {"w", "d", "h", "m"};
        StringBuilder out = new StringBuilder();
        int shown = 0;
        for (int i = 0; i < sizes.length && shown < 2; i++) {
            long count = seconds / sizes[i];
            if (count > 0 || shown > 0) {
                if (count > 0) {
                    if (out.length() > 0) {
                        out.append(' ');
                    }
                    out.append(count).append(names[i]);
                }
                shown++;
                seconds %= sizes[i];
            }
        }
        return out.toString();
    }
}
