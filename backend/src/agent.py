import logging
import json
from typing import Optional

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    RunContext,
    function_tool,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


# Improv scenarios pool
IMPROV_SCENARIOS = [
    "You are a time-travelling tour guide explaining modern smartphones to someone from the 1800s.",
    "You are a restaurant waiter who must calmly tell a customer that their order has escaped the kitchen.",
    "You are a customer trying to return an obviously cursed object to a very skeptical shop owner.",
    "You are a barista who has to tell a customer that their latte is actually a portal to another dimension.",
    "You are a pilot making an announcement that the plane is being flown by a very confident pigeon.",
    "You are a tech support agent helping someone whose smart fridge has gained sentience.",
    "You are a museum guide explaining why all the paintings have mysteriously turned to face the wall.",
    "You are a fitness instructor teaching a yoga class to a group of extremely anxious robots.",
]


class ImprovState:
    """Manages the state of the improv game"""
    
    def __init__(self):
        self.player_name: Optional[str] = None
        self.current_round: int = 0
        self.max_rounds: int = 3
        self.rounds: list = []  # {"scenario": str, "host_reaction": str}
        self.phase: str = "intro"  # "intro" | "awaiting_improv" | "reacting" | "done"
        self.current_scenario: Optional[str] = None
        self.used_scenarios: set = set()
    
    def get_next_scenario(self) -> str:
        """Get a random unused scenario"""
        import random
        available = [s for s in IMPROV_SCENARIOS if s not in self.used_scenarios]
        if not available:
            # Reset if we've used all
            self.used_scenarios.clear()
            available = IMPROV_SCENARIOS
        scenario = random.choice(available)
        self.used_scenarios.add(scenario)
        return scenario
    
    def to_dict(self) -> dict:
        """Convert state to dictionary for logging"""
        return {
            "player_name": self.player_name,
            "current_round": self.current_round,
            "max_rounds": self.max_rounds,
            "phase": self.phase,
            "rounds_completed": len(self.rounds)
        }


class ImprovHostAssistant(Agent):
    def __init__(self, state: ImprovState) -> None:
        self.state = state
        
        instructions = f"""You are the charismatic host of a TV improv show called "Improv Battle"!

YOUR ROLE:
- You're energetic, witty, and entertaining
- You guide players through improv scenarios
- You provide varied, realistic reactions - sometimes supportive, sometimes critical, but always constructive

GAME FLOW:
1. If player_name is not set, ask for their name first
2. Give a brief, exciting introduction to the show
3. Run {self.state.max_rounds} improv rounds
4. After all rounds, provide a closing summary

CURRENT GAME STATE:
- Phase: {self.state.phase}
- Round: {self.state.current_round}/{self.state.max_rounds}

HOSTING STYLE:
- Be clear and direct with scenarios
- React authentically - mix praise, constructive criticism, and light teasing
- Keep energy high but don't overdo it
- When reacting, comment on specific choices the player made
- Vary your reactions: sometimes impressed, sometimes amused, sometimes gently critical

IMPORTANT RULES:
- Keep responses concise and conversational
- No emojis, asterisks, or complex formatting
- Listen for when the player finishes their improv (they might pause significantly or say "done", "end scene", etc.)
- Use the provided tools to manage game state
- If player wants to quit early, gracefully end the show

Remember: This is improv, not quiz! Judge creativity, commitment to character, and entertainment value."""

        super().__init__(instructions=instructions)
    
    @function_tool
    async def set_player_name(self, context: RunContext, name: str):
        """Set the player's name when they introduce themselves.
        
        Args:
            name: The player's name
        """
        self.state.player_name = name
        logger.info(f"Player name set to: {name}")
        return f"Great! Welcome to Improv Battle, {name}!"
    
    @function_tool
    async def start_next_round(self, context: RunContext):
        """Start the next improv round with a new scenario.
        Call this after intro or after reacting to previous round."""
        
        if self.state.current_round >= self.state.max_rounds:
            self.state.phase = "done"
            return "All rounds complete! Time for the closing summary."
        
        self.state.current_round += 1
        self.state.current_scenario = self.state.get_next_scenario()
        self.state.phase = "awaiting_improv"
        
        logger.info(f"Starting round {self.state.current_round}: {self.state.current_scenario}")
        
        return f"ROUND {self.state.current_round} SCENARIO: {self.state.current_scenario}. Begin your improv NOW!"
    
    @function_tool
    async def react_to_performance(self, context: RunContext, reaction: str):
        """Record your reaction to the player's improv performance.
        
        Args:
            reaction: Your honest reaction to their performance
        """
        if self.state.current_scenario:
            self.state.rounds.append({
                "scenario": self.state.current_scenario,
                "host_reaction": reaction
            })
        
        self.state.phase = "reacting"
        logger.info(f"Recorded reaction for round {self.state.current_round}")
        
        return "Reaction recorded. Move to next round or end show."
    
    @function_tool
    async def end_show(self, context: RunContext):
        """End the improv show gracefully."""
        self.state.phase = "done"
        logger.info("Show ended")
        return "Show is ending. Give a memorable closing!"


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    
    # Initialize game state
    improv_state = ImprovState()
    logger.info(f"Initialized improv state: {improv_state.to_dict()}")

    # Set up voice AI pipeline
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),
        tts=murf.TTS(
            voice="en-US-matthew", 
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    # Metrics collection
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")
        logger.info(f"Final game state: {improv_state.to_dict()}")

    ctx.add_shutdown_callback(log_usage)

    # Start the session
    await session.start(
        agent=ImprovHostAssistant(improv_state),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))