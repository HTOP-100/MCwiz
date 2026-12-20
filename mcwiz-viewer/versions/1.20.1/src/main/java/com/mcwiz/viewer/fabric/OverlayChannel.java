package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.OverlayProtocol;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayNetworking;
import net.fabricmc.fabric.api.networking.v1.PacketByteBufs;
import net.minecraft.network.FriendlyByteBuf;
import net.minecraft.resources.ResourceLocation;

/**
 * The plugin channel {@code mcwiz:overlay}: raw bytes both ways, whose meaning is up to {@link OverlayProtocol}.
 *
 * <p>Before 1.20.5 a plugin message is a channel id and a buffer, with no payload class. The size limits are the
 * game's own: {@code ClientboundCustomPayloadPacket} refuses more than 1048576 bytes before Fabric sees the message,
 * {@code ServerboundCustomPayloadPacket} more than 32767.
 */
final class OverlayChannel {
    static final ResourceLocation ID = new ResourceLocation(
            OverlayProtocol.CHANNEL_NAMESPACE, OverlayProtocol.CHANNEL_PATH);

    /**
     * Copies the message out of the buffer. Fabric calls the receiver on the network thread and owns the buffer only
     * for the duration of that call, so the bytes are taken there and handed to the client thread as an array.
     */
    static byte[] read(FriendlyByteBuf buf) {
        byte[] bytes = new byte[buf.readableBytes()];
        buf.readBytes(bytes);
        return bytes;
    }

    static void send(byte[] message) {
        FriendlyByteBuf buf = PacketByteBufs.create();
        buf.writeBytes(message);
        ClientPlayNetworking.send(ID, buf);
    }

    private OverlayChannel() {
    }
}
