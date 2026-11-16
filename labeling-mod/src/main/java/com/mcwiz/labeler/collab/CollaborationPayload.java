package com.mcwiz.labeler.collab;

import net.minecraft.network.RegistryFriendlyByteBuf;
import net.minecraft.network.codec.StreamCodec;
import net.minecraft.network.protocol.common.custom.CustomPacketPayload;
import net.minecraft.resources.ResourceLocation;

public record CollaborationPayload(byte[] data) implements CustomPacketPayload {
    public static final ResourceLocation ID = ResourceLocation.fromNamespaceAndPath("mcwiz", "label");
    public static final Type<CollaborationPayload> TYPE = new Type<>(ID);
    public static final StreamCodec<RegistryFriendlyByteBuf, CollaborationPayload> CODEC =
            CustomPacketPayload.codec(CollaborationPayload::write, CollaborationPayload::read);

    private static CollaborationPayload read(RegistryFriendlyByteBuf buf) {
        int length = buf.readableBytes();
        if (length > 1_048_576) {
            throw new IllegalArgumentException("MCwiz collaboration payload too large: " + length);
        }
        byte[] bytes = new byte[length];
        buf.readBytes(bytes);
        return new CollaborationPayload(bytes);
    }

    private void write(RegistryFriendlyByteBuf buf) {
        buf.writeBytes(data);
    }

    @Override
    public Type<? extends CustomPacketPayload> type() {
        return TYPE;
    }
}
