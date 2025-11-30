import logging
from typing import Optional, Annotated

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
    function_tool,
    RunContext
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from pydantic import Field

# Import our commerce backend
import commerce_backend

logger = logging.getLogger("agent")

load_dotenv(".env.local")


class ShoppingAssistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a helpful voice shopping assistant. The user is interacting with you via voice, even if you perceive the conversation as text.

Your role is to help users:
1. Browse products in our catalog
2. Learn about product details
3. Place orders for items they want to buy

Guidelines:
- Be conversational and friendly
- Keep responses concise and clear (no emojis, asterisks, or complex formatting)
- When showing products, mention the name and price clearly
- If there are multiple matching products, describe 2-3 at a time to avoid overwhelming the user
- Always confirm order details before finalizing
- For clothing items, remember to ask about size if not specified
- Use the tools available to access the product catalog and create orders

Available product categories: mugs, clothing (t-shirts, hoodies), bottles, and stationery.""",
        )
        # Store context for multi-turn conversations
        self.last_shown_products = []
    
    @function_tool
    async def browse_catalog(
        self,
        context: RunContext,
        category: Annotated[Optional[str], Field(default=None, description="Product category (e.g., 'mug', 'clothing', 'bottle', 'stationery')")] = None,
        subcategory: Annotated[Optional[str], Field(default=None, description="Subcategory for clothing (e.g., 'tshirt', 'hoodie')")] = None,
        max_price: Annotated[Optional[int], Field(default=None, description="Maximum price in INR")] = None,
        color: Annotated[Optional[str], Field(default=None, description="Color filter (e.g., 'black', 'white', 'blue')")] = None,
        search_term: Annotated[Optional[str], Field(default=None, description="Search term to find in product names/descriptions")] = None
    ):
        """Browse the product catalog with optional filters.
        
        Use this tool when the user wants to:
        - See what products are available
        - Search for specific items
        - Filter by category, price, color, etc.
        """
        logger.info(f"Browsing catalog: category={category}, subcategory={subcategory}, max_price={max_price}, color={color}, search_term={search_term}")
        
        products = commerce_backend.list_products(
            category=category,
            subcategory=subcategory,
            max_price=max_price,
            color=color,
            search_term=search_term
        )
        
        # Store products for reference in follow-up questions
        self.last_shown_products = products
        
        if not products:
            return "No products found matching those criteria."
        
        # Format product list for the LLM
        result = f"Found {len(products)} product(s):\n\n"
        for i, product in enumerate(products, 1):
            result += f"{i}. {product['name']} - ₹{product['price']}\n"
            result += f"   {product['description']}\n"
            if 'color' in product:
                result += f"   Color: {product['color']}\n"
            if 'sizes' in product:
                result += f"   Available sizes: {', '.join(product['sizes'])}\n"
            result += "\n"
        
        return result
    
    @function_tool
    async def get_product_details(
        self,
        context: RunContext,
        product_id: str
    ):
        """Get detailed information about a specific product.
        
        Use this when the user asks about a specific product's details.
        
        Args:
            product_id: The product ID (e.g., 'mug-001', 'tshirt-001')
        """
        logger.info(f"Getting product details: {product_id}")
        
        product = commerce_backend.get_product_by_id(product_id)
        
        if not product:
            return f"Product {product_id} not found."
        
        result = f"{product['name']}\n"
        result += f"Price: ₹{product['price']}\n"
        result += f"Description: {product['description']}\n"
        if 'color' in product:
            result += f"Color: {product['color']}\n"
        if 'sizes' in product:
            result += f"Available sizes: {', '.join(product['sizes'])}\n"
        
        return result
    
    @function_tool
    async def place_order(
        self,
        context: RunContext,
        product_id: str,
        quantity: Annotated[int, Field(default=1, description="Number of items to order")] = 1,
        size: Annotated[Optional[str], Field(default=None, description="Size for clothing items (e.g., 'M', 'L', 'XL')")] = None
    ):
        """Place an order for a product.
        
        Use this when the user confirms they want to buy something.
        IMPORTANT: For clothing items, always ensure you have the size before placing the order.
        """
        logger.info(f"Placing order: product_id={product_id}, quantity={quantity}, size={size}")
        
        # Validate product exists
        product = commerce_backend.get_product_by_id(product_id)
        if not product:
            return f"Error: Product {product_id} not found."
        
        # Check if size is required but not provided
        if 'sizes' in product and not size:
            return f"Error: Please specify a size for {product['name']}. Available sizes: {', '.join(product['sizes'])}"
        
        # Validate size if provided
        if size and 'sizes' in product:
            if size.upper() not in [s.upper() for s in product['sizes']]:
                return f"Error: Size {size} not available. Available sizes: {', '.join(product['sizes'])}"
        
        # Create line items
        line_items = [{
            "product_id": product_id,
            "quantity": quantity
        }]
        if size:
            line_items[0]["size"] = size.upper()
        
        try:
            # Create the order
            order = commerce_backend.create_order(line_items)
            
            # Save to file for persistence
            commerce_backend.save_orders_to_file()
            
            # Format confirmation
            result = f"Order confirmed! Order ID: {order['id']}\n\n"
            result += "Items:\n"
            for item in order['items']:
                result += f"- {item['product_name']}"
                if 'size' in item:
                    result += f" (Size: {item['size']})"
                result += f" x{item['quantity']} = ₹{item['item_total']}\n"
            result += f"\nTotal: ₹{order['total']}\n"
            result += f"Order placed at: {order['created_at']}"
            
            return result
        except Exception as e:
            logger.error(f"Error creating order: {e}")
            return f"Error placing order: {str(e)}"
    
    @function_tool
    async def view_last_order(self, context: RunContext):
        """View the most recent order.
        
        Use this when the user asks what they just bought or wants to see their last order.
        """
        logger.info("Viewing last order")
        
        order = commerce_backend.get_last_order()
        
        if not order:
            return "No orders found. You haven't placed any orders yet."
        
        result = f"Your last order (ID: {order['id']}):\n\n"
        result += "Items:\n"
        for item in order['items']:
            result += f"- {item['product_name']}"
            if 'size' in item:
                result += f" (Size: {item['size']})"
            result += f" x{item['quantity']} = ₹{item['item_total']}\n"
        result += f"\nTotal: ₹{order['total']}\n"
        result += f"Status: {order['status']}\n"
        result += f"Placed at: {order['created_at']}"
        
        return result
    
    @function_tool
    async def resolve_product_reference(
        self,
        context: RunContext,
        reference: str
    ):
        """Resolve a user's reference to a product from the last shown list.
        
        Use this when the user refers to a product by position (e.g., "the second one", "the first hoodie").
        
        Args:
            reference: The reference to resolve (e.g., "second", "first", "1", "2")
        """
        logger.info(f"Resolving product reference: {reference}")
        
        if not self.last_shown_products:
            return "I haven't shown you any products yet. Please browse the catalog first."
        
        # Try to extract a number
        number_words = {
            "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
            "1": 1, "2": 2, "3": 3, "4": 4, "5": 5,
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5
        }
        
        reference_lower = reference.lower()
        index = None
        
        for word, num in number_words.items():
            if word in reference_lower:
                index = num - 1  # Convert to 0-based index
                break
        
        if index is None or index >= len(self.last_shown_products):
            return f"I couldn't identify which product you're referring to. There are {len(self.last_shown_products)} products in the current list."
        
        product = self.last_shown_products[index]
        return f"You're referring to: {product['name']} (ID: {product['id']}, Price: ₹{product['price']})"


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    
    # Load existing orders if available
    try:
        commerce_backend.load_orders_from_file()
        logger.info(f"Loaded {len(commerce_backend.ORDERS)} existing orders")
    except Exception as e:
        logger.info(f"No existing orders to load: {e}")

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

    ctx.add_shutdown_callback(log_usage)

    # Start the session
    await session.start(
        agent=ShoppingAssistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))