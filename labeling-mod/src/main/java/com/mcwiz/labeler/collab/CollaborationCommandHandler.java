package com.mcwiz.labeler.collab;

import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.suggestion.SuggestionProvider;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandManager;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.command.v2.FabricClientCommandSource;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.network.chat.Component;

import java.util.List;

public final class CollaborationCommandHandler {
    /** Free-word arguments keep accepting anything; these only make Tab list the usual values. */
    private static final SuggestionProvider<FabricClientCommandSource> REVIEW_STATUSES =
            (context, builder) -> SharedSuggestionProvider.suggest(
                    List.of("accepted", "rejected_hard", "rejected_ignore"), builder);
    private static final SuggestionProvider<FabricClientCommandSource> CATEGORIES =
            (context, builder) -> SharedSuggestionProvider.suggest(LabelWorkflow.categoryIds(), builder);

    public static void register() {
        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) -> {
            dispatcher.register(ClientCommandManager.literal("mcwizcollab")
                    .then(ClientCommandManager.literal("join")
                            .then(ClientCommandManager.argument("session", StringArgumentType.word())
                                    .executes(context -> {
                                        CollaborationClient.join(StringArgumentType.getString(context, "session"));
                                        context.getSource().sendFeedback(Component.literal("Joined MCwiz collaboration session"));
                                        return 1;
                                    })))
                    .then(ClientCommandManager.literal("new")
                            .then(ClientCommandManager.argument("category", StringArgumentType.word()).suggests(CATEGORIES)
                                    .executes(context -> {
                                        String category = StringArgumentType.getString(context, "category");
                                        String id = category + "-" + Long.toUnsignedString(System.currentTimeMillis(), 36);
                                        CollaborationClient.createLabel(category, id, null);
                                        context.getSource().sendFeedback(Component.literal("Created MCwiz draft label " + id));
                                        return 1;
                                    })
                                    .then(ClientCommandManager.argument("id", StringArgumentType.word())
                                            .executes(context -> {
                                                String category = StringArgumentType.getString(context, "category");
                                                String id = StringArgumentType.getString(context, "id");
                                                CollaborationClient.createLabel(category, id, null);
                                                context.getSource().sendFeedback(Component.literal("Created MCwiz draft label " + id));
                                                return 1;
                                            }))))
                    .then(ClientCommandManager.literal("confirm-switch")
                            .then(ClientCommandManager.argument("labelId", StringArgumentType.word())
                                    .executes(context -> {
                                        LabelWorkflow.confirmSwitch(StringArgumentType.getString(context, "labelId"));
                                        return 1;
                                    })))
                    .then(ClientCommandManager.literal("cancel-selection")
                            .executes(context -> {
                                LabelWorkflow.cancelSelection();
                                return 1;
                            }))
                    .then(ClientCommandManager.literal("choose-category")
                            .then(ClientCommandManager.argument("category", StringArgumentType.word()).suggests(CATEGORIES)
                                    .executes(context -> {
                                        LabelWorkflow.chooseCategory(StringArgumentType.getString(context, "category"));
                                        return 1;
                                    })))
                    .then(ClientCommandManager.literal("leave")
                            .executes(context -> {
                                CollaborationClient.leave();
                                context.getSource().sendFeedback(Component.literal("Left MCwiz collaboration session"));
                                return 1;
                            }))
                    .then(ClientCommandManager.literal("category")
                            .then(ClientCommandManager.argument("category", StringArgumentType.word()).suggests(CATEGORIES)
                                    .executes(context -> {
                                        CollaborationClient.sendMetadata(
                                                StringArgumentType.getString(context, "category"),
                                                null);
                                        context.getSource().sendFeedback(Component.literal("Updated MCwiz label category"));
                                        return 1;
                                    })
                                    .then(ClientCommandManager.argument("description", StringArgumentType.greedyString())
                                            .executes(context -> {
                                                CollaborationClient.sendMetadata(
                                                        StringArgumentType.getString(context, "category"),
                                                        StringArgumentType.getString(context, "description"));
                                                context.getSource().sendFeedback(Component.literal("Updated MCwiz label category"));
                                                return 1;
                                            }))))
                    .then(ClientCommandManager.literal("labels")
                            .executes(context -> {
                                CollaborationClient.requestLabelIndex();
                                context.getSource().sendFeedback(Component.literal("Requested MCwiz draft label index"));
                                return 1;
                            }))
                    .then(ClientCommandManager.literal("review")
                            .then(ClientCommandManager.argument("status", StringArgumentType.word()).suggests(REVIEW_STATUSES)
                                    .executes(context -> {
                                        CollaborationClient.sendReview(
                                                StringArgumentType.getString(context, "status"),
                                                "",
                                                "",
                                                "");
                                        context.getSource().sendFeedback(Component.literal("Updated MCwiz review status"));
                                        return 1;
                                    })
                                    .then(ClientCommandManager.argument("category", StringArgumentType.word()).suggests(CATEGORIES)
                                            .executes(context -> {
                                                CollaborationClient.sendReview(
                                                        StringArgumentType.getString(context, "status"),
                                                        StringArgumentType.getString(context, "category"),
                                                        "",
                                                        "");
                                                context.getSource().sendFeedback(Component.literal("Updated MCwiz review status"));
                                                return 1;
                                            })
                                            .then(ClientCommandManager.argument("tags", StringArgumentType.greedyString())
                                                    .executes(context -> {
                                                        CollaborationClient.sendReview(
                                                                StringArgumentType.getString(context, "status"),
                                                                StringArgumentType.getString(context, "category"),
                                                                StringArgumentType.getString(context, "tags"),
                                                                "");
                                                        context.getSource().sendFeedback(Component.literal("Updated MCwiz review status"));
                                                        return 1;
                                                    })))))
                    .then(ClientCommandManager.literal("review-label")
                            .then(ClientCommandManager.argument("labelId", StringArgumentType.word())
                                    .then(ClientCommandManager.argument("status", StringArgumentType.word()).suggests(REVIEW_STATUSES)
                                            .executes(context -> {
                                                CollaborationClient.reviewLabel(
                                                        StringArgumentType.getString(context, "labelId"),
                                                        StringArgumentType.getString(context, "status"),
                                                        "",
                                                        "",
                                                        "");
                                                context.getSource().sendFeedback(Component.literal("Queued MCwiz review update"));
                                                return 1;
                                            })
                                            .then(ClientCommandManager.argument("category", StringArgumentType.word()).suggests(CATEGORIES)
                                                    .executes(context -> {
                                                        CollaborationClient.reviewLabel(
                                                                StringArgumentType.getString(context, "labelId"),
                                                                StringArgumentType.getString(context, "status"),
                                                                StringArgumentType.getString(context, "category"),
                                                                "",
                                                                "");
                                                        context.getSource().sendFeedback(Component.literal("Queued MCwiz review update"));
                                                        return 1;
                                                    })
                                                    .then(ClientCommandManager.argument("tags", StringArgumentType.greedyString())
                                                            .executes(context -> {
                                                                CollaborationClient.reviewLabel(
                                                                        StringArgumentType.getString(context, "labelId"),
                                                                        StringArgumentType.getString(context, "status"),
                                                                        StringArgumentType.getString(context, "category"),
                                                                        StringArgumentType.getString(context, "tags"),
                                                                        "");
                                                                context.getSource().sendFeedback(Component.literal("Queued MCwiz review update"));
                                                                return 1;
                                                            }))))))
                    .then(ClientCommandManager.literal("begin")
                            .executes(context -> {
                                if (CollaborationClient.beginCurrentMask(true)) {
                                    context.getSource().sendFeedback(Component.literal("Sent current selection as filled server mask"));
                                }
                                return 1;
                            }))
                    .then(ClientCommandManager.literal("begin-empty")
                            .executes(context -> {
                                if (CollaborationClient.beginCurrentMask(false)) {
                                    context.getSource().sendFeedback(Component.literal("Sent current selection as empty server mask"));
                                }
                                return 1;
                            }))
                    .then(ClientCommandManager.literal("selection")
                            .executes(context -> {
                                CollaborationClient.sendSelectionIfActive();
                                context.getSource().sendFeedback(Component.literal("Sent current selection to collaborators"));
                                return 1;
                            }))
                    .then(ClientCommandManager.literal("export")
                            .then(ClientCommandManager.argument("category", StringArgumentType.word()).suggests(CATEGORIES)
                                    .executes(context -> {
                                        CollaborationClient.sendServerExport(
                                                StringArgumentType.getString(context, "category"),
                                                null);
                                        context.getSource().sendFeedback(Component.literal("Requested server export"));
                                        return 1;
                                    })
                                    .then(ClientCommandManager.argument("description", StringArgumentType.greedyString())
                                            .executes(context -> {
                                                CollaborationClient.sendServerExport(
                                                        StringArgumentType.getString(context, "category"),
                                                        StringArgumentType.getString(context, "description"));
                                                context.getSource().sendFeedback(Component.literal("Requested server export"));
                                                return 1;
                                            })))));

            dispatcher.register(ClientCommandManager.literal("category")
                    .executes(context -> {
                        LabelWorkflow.showCategoryPromptForCurrentLabel();
                        return 1;
                    }));
        });
    }

    private CollaborationCommandHandler() {
    }
}
