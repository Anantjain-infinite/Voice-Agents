"""
E-commerce backend following ACP-inspired patterns.
Provides product catalog management and order processing.
"""

import json
from datetime import datetime
from typing import Optional

# Product Catalog
PRODUCTS = [
    {
        "id": "mug-001",
        "name": "Stoneware Coffee Mug",
        "description": "Handcrafted ceramic mug, 350ml capacity",
        "price": 800,
        "currency": "INR",
        "category": "mug",
        "color": "white",
        "in_stock": True
    },
    {
        "id": "mug-002",
        "name": "Thermal Travel Mug",
        "description": "Insulated stainless steel, keeps drinks hot for 6 hours",
        "price": 1200,
        "currency": "INR",
        "category": "mug",
        "color": "black",
        "in_stock": True
    },
    {
        "id": "tshirt-001",
        "name": "Cotton Crew Neck T-Shirt",
        "description": "100% organic cotton, comfortable fit",
        "price": 699,
        "currency": "INR",
        "category": "clothing",
        "subcategory": "tshirt",
        "color": "blue",
        "sizes": ["S", "M", "L", "XL"],
        "in_stock": True
    },
    {
        "id": "tshirt-002",
        "name": "V-Neck Performance T-Shirt",
        "description": "Moisture-wicking fabric, athletic fit",
        "price": 899,
        "currency": "INR",
        "category": "clothing",
        "subcategory": "tshirt",
        "color": "black",
        "sizes": ["M", "L", "XL"],
        "in_stock": True
    },
    {
        "id": "hoodie-001",
        "name": "Classic Pullover Hoodie",
        "description": "Cotton-poly blend, kangaroo pocket",
        "price": 1899,
        "currency": "INR",
        "category": "clothing",
        "subcategory": "hoodie",
        "color": "gray",
        "sizes": ["S", "M", "L", "XL"],
        "in_stock": True
    },
    {
        "id": "hoodie-002",
        "name": "Zip-Up Athletic Hoodie",
        "description": "Lightweight, perfect for workouts",
        "price": 2199,
        "currency": "INR",
        "category": "clothing",
        "subcategory": "hoodie",
        "color": "black",
        "sizes": ["M", "L", "XL", "XXL"],
        "in_stock": True
    },
    {
        "id": "bottle-001",
        "name": "Stainless Steel Water Bottle",
        "description": "1 liter capacity, leak-proof lid",
        "price": 599,
        "currency": "INR",
        "category": "bottle",
        "color": "silver",
        "in_stock": True
    },
    {
        "id": "notebook-001",
        "name": "Leather Bound Journal",
        "description": "A5 size, 200 pages of premium paper",
        "price": 1299,
        "currency": "INR",
        "category": "stationery",
        "color": "brown",
        "in_stock": True
    }
]

# Orders storage (in-memory for this implementation)
ORDERS = []


def list_products(
    category: Optional[str] = None,
    subcategory: Optional[str] = None,
    max_price: Optional[int] = None,
    color: Optional[str] = None,
    search_term: Optional[str] = None
) -> list[dict]:
    """
    List products from the catalog with optional filtering.
    
    Args:
        category: Filter by category (e.g., 'mug', 'clothing')
        subcategory: Filter by subcategory (e.g., 'tshirt', 'hoodie')
        max_price: Maximum price filter
        color: Filter by color
        search_term: Search in name and description
    
    Returns:
        List of matching products
    """
    results = PRODUCTS.copy()
    
    # Apply category filter
    if category:
        category_lower = category.lower()
        results = [p for p in results if p.get("category", "").lower() == category_lower]
    
    # Apply subcategory filter
    if subcategory:
        subcategory_lower = subcategory.lower()
        results = [p for p in results if p.get("subcategory", "").lower() == subcategory_lower]
    
    # Apply price filter
    if max_price:
        results = [p for p in results if p["price"] <= max_price]
    
    # Apply color filter
    if color:
        color_lower = color.lower()
        results = [p for p in results if p.get("color", "").lower() == color_lower]
    
    # Apply search term
    if search_term:
        search_lower = search_term.lower()
        results = [
            p for p in results
            if search_lower in p["name"].lower() or search_lower in p.get("description", "").lower()
        ]
    
    # Only return in-stock items
    results = [p for p in results if p.get("in_stock", True)]
    
    return results


def get_product_by_id(product_id: str) -> Optional[dict]:
    """
    Get a single product by its ID.
    
    Args:
        product_id: The product ID to look up
    
    Returns:
        Product dict or None if not found
    """
    for product in PRODUCTS:
        if product["id"] == product_id:
            return product
    return None


def create_order(line_items: list[dict]) -> dict:
    """
    Create a new order.
    
    Args:
        line_items: List of items, each with:
            - product_id: str
            - quantity: int
            - size: str (optional, for clothing items)
    
    Returns:
        Created order dict with:
            - id: Order ID
            - items: Detailed line items with product info
            - total: Total price
            - currency: Currency code
            - created_at: ISO timestamp
    """
    # Generate order ID
    order_id = f"ORD-{len(ORDERS) + 1:04d}"
    
    # Process line items and calculate total
    detailed_items = []
    total = 0
    currency = "INR"  # Default currency
    
    for item in line_items:
        product = get_product_by_id(item["product_id"])
        if not product:
            raise ValueError(f"Product not found: {item['product_id']}")
        
        quantity = item.get("quantity", 1)
        item_total = product["price"] * quantity
        total += item_total
        
        detailed_item = {
            "product_id": product["id"],
            "product_name": product["name"],
            "quantity": quantity,
            "unit_price": product["price"],
            "item_total": item_total,
        }
        
        # Add size if specified
        if "size" in item:
            detailed_item["size"] = item["size"]
        
        detailed_items.append(detailed_item)
    
    # Create order object
    order = {
        "id": order_id,
        "items": detailed_items,
        "total": total,
        "currency": currency,
        "created_at": datetime.now().isoformat(),
        "status": "confirmed"
    }
    
    # Store order
    ORDERS.append(order)
    
    return order


def get_last_order() -> Optional[dict]:
    """
    Get the most recent order.
    
    Returns:
        Most recent order dict or None if no orders exist
    """
    if not ORDERS:
        return None
    return ORDERS[-1]


def get_order_by_id(order_id: str) -> Optional[dict]:
    """
    Get an order by its ID.
    
    Args:
        order_id: The order ID to look up
    
    Returns:
        Order dict or None if not found
    """
    for order in ORDERS:
        if order["id"] == order_id:
            return order
    return None


def get_all_orders() -> list[dict]:
    """
    Get all orders.
    
    Returns:
        List of all orders
    """
    return ORDERS.copy()


def save_orders_to_file(filename: str = "orders.json"):
    """
    Persist orders to a JSON file.
    
    Args:
        filename: Path to the JSON file
    """
    with open(filename, "w") as f:
        json.dump(ORDERS, f, indent=2)


def load_orders_from_file(filename: str = "orders.json"):
    """
    Load orders from a JSON file.
    
    Args:
        filename: Path to the JSON file
    """
    global ORDERS
    try:
        with open(filename, "r") as f:
            ORDERS = json.load(f)
    except FileNotFoundError:
        ORDERS = []