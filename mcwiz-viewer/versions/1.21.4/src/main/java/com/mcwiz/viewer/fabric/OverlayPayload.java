package com.mcwiz.viewer.fabric;

import com.mcwiz.viewer.core.OverlayProtocol;
import net.minecraft.network.RegistryFriendlyByteBuf;
import net.minecraft.network.codec.StreamCodec;
import net.minecraft.network.protocol.common.custom.CustomPacketPayload;
import net.minecraft.resources.ResourceLocation;

/** The bytes of one message on the overlay channel; what they mean is up to {@link OverlayProtocol}. */
public record OverlayPayload(byte[] data) implements CustomPacketPayload {
    public static final ResourceLocation ID = ResourceLocation.fromNamespaceAndPath(
            OverlayProtocol.CHANNEL_NAMESPACE, OverlayProtocol.CHANNEL_PATH);
    public static final Type<OverlayPayload> TYPE = new Type<>(ID);
    public static final StreamCodec<RegistryFriendlyByteBuf, OverlayPayload> CODEC =
            CustomPacketPayload.codec(OverlayPayload::write, OverlayPayload::read);

    private static OverlayPayload read(RegistryFriendlyByteBuf buf) {
        int length = buf.readableBytes();
        if (length > 1_048_576) {
            throw new IllegalArgumentException("MCwiz overlay message too large: " + length);
        }
        byte[] bytes = new byte[length];
        buf.readBytes(bytes);
        return new OverlayPayload(bytes);
    }

    private void write(RegistryFriendlyByteBuf buf) {
        buf.writeBytes(data);
    }

    @Override
    public Type<? extends CustomPacketPayload> type() {
        return TYPE;
    }
}
