import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union, Any
from sqlalchemy import create_engine, Engine
from smolagents import OpenAIServerModel, ToolCallingAgent, tool
import asyncio

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })

        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


from datetime import datetime
from typing import Dict, Union
import pandas as pd

def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete, dynamically updated financial report for the company as of a specific date.

    This includes:
    - Cash balance (starting balance ± net transaction flow)
    - Inventory valuation (based on latest stock and unit prices)
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products
    """
    # Normalize input date
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # === Fetch base data from database ===
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)

    # Fetch all relevant transactions up to the as_of_date
    transactions_df = pd.read_sql(
        """
        SELECT item_name, transaction_type, units AS quantity, price, transaction_date
        FROM transactions
        WHERE transaction_date <= :date
        """,
        db_engine,
        params={"date": as_of_date},
    )

    # === Compute cash and inventory dynamically ===

    # Define a starting cash baseline (could also query your finance table)
    STARTING_CASH = 45000.0

    # Compute total inflows (sales) and outflows (stock_orders)
    total_sales = (
        transactions_df.loc[transactions_df["transaction_type"] == "sales", "price"]
        * transactions_df.loc[transactions_df["transaction_type"] == "sales", "quantity"]
    ).sum()

    total_purchases = (
        transactions_df.loc[transactions_df["transaction_type"] == "stock_orders", "price"]
        * transactions_df.loc[transactions_df["transaction_type"] == "stock_orders", "quantity"]
    ).sum()

    # Updated cash balance
    cash_balance = STARTING_CASH + total_sales - total_purchases

    # === Compute inventory value ===
    inventory_value = 0.0
    inventory_summary = []

    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": round(item_value, 2),
        })

    # === Identify top-selling products ===
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price * units) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    # === Return structured report ===
    return {
        "as_of_date": as_of_date,
        "cash_balance": round(cash_balance, 2),
        "inventory_value": round(inventory_value, 2),
        "total_assets": round(cash_balance + inventory_value, 2),
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }

def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.

dotenv.load_dotenv(".env")

model = OpenAIServerModel(
    model_id="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    api_base="https://openai.vocareum.com/v1",
)

"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""

# Tools for inventory agent
# Tools for quoting agent
# Tools for ordering agent
# Set up your agents and create an orchestration agent that will manage them.
# Run your test scenarios by writing them here. Make sure to keep track of them.

@tool
def tool_check_inventory(item_name: str, as_of_date: str) -> Dict[str, Any]:

    """
    Retrieve the current inventory status for a specific paper item.

    This tool queries the internal inventory database to determine how many
    units of a given paper type are available as of a specified date.  It
    ensures that agents can make accurate decisions before generating quotes
    or fulfilling orders.

    Args:
        item_name (str): The exact name of the paper product to check, e.g., "A4 Paper" 
        or "Cardstock 200 gsm" 
        as_of_date (str): The date is formatted as (YYYY-MM-DD) for which
        inventory should be retrieved.

    Returns:
        Dict[str, Any]: A dictionary containing:
            - **item_name** (str): The name of the item queried.  
            - **available_qty** (int): Quantity currently in stock.  
            - **as_of_date** (str): The date of the inventory snapshot.  
            - **status** (str): Either `"in_stock"`, `"low_stock"`, or `"out_of_stock"`.
    """

    return get_stock_level(item_name, as_of_date)

@tool
def tool_supplier_timeline(item_name: str, start_date: str, quantity: int) -> Dict[str, Any]:

    """
    Estimate the expected delivery date from the paper supplier.

    This tool determines when new stock can arrive from the supplier based on
    the desired quantity and a reference start date.  Useful for planning
    replenishment or providing delivery timelines to customers.

    Args:
        item_name (str): The name of the product to reorder or restock.  
        start_date (str): Starting date of the inquiry (YYYY-MM-DD).  
        quantity (int): Number of units requested from the supplier.

    Returns:
        Dict[str, Any]: A dictionary containing:
            - **item_name** (str): The product name.  
            - **quantity** (int): Quantity requested from supplier.  
            - **expected_delivery_date** (str): ISO date of estimated arrival.  
            - **lead_time_days** (int): Computed delivery lead time in days.
    """

    eta = get_supplier_delivery_date(start_date, quantity)
    return {"item_name": item_name, "quantity": quantity, "expected_delivery_date": eta}

@tool
def tool_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict[str, Any]]:
    """
    Retrieve a list of historical quotes matching given search terms.

    This tool queries the quote history to provide context for pricing decisions
    based on previous customer requests or similar products.

    Args:
        search_terms (List[str]): A list of keywords or item names to search in past quotes.
        limit (int): Maximum number of past quotes to retrieve (default: 5).

    Returns:
        List[Dict[str, Any]]: A structured list of previous quotes. Each dictionary includes
        keys such as 'quote_id', 'request', 'explanation', 'price', and 'date'.
    """
    try:
        results = search_quote_history(search_terms, limit)

        # Normalize results — ensure each element is a dict
        if isinstance(results, list):
            cleaned = []
            for i, item in enumerate(results):
                if isinstance(item, dict):
                    cleaned.append(item)
                else:
                    # fallback if item is a string or malformed record
                    cleaned.append({
                        "index": i,
                        "raw_result": str(item)
                    })
            return cleaned
        else:
            return [{"raw_result": str(results)}]

    except Exception as e:
        return [{"error": f"Error retrieving quote history: {e}"}]

@tool
def tool_price_quote(item_name: str, quantity: int, base_price: float) -> Dict[str, Any]:

    """
    Generate a new price quote for a requested paper item.

    This tool calculates the total cost of an order by multiplying quantity
    and base price, then applies bulk discounts according to internal pricing
    policy (e.g., 5 % for orders above 1 000 units).

    Args:
        item_name (str): The paper product to quote.  
        quantity (int): Number of units requested by the customer.  
        base_price (float): Standard unit price before discounts.

    Returns:
        Dict[str, Any]: Quote information including:
            - **item_name** (str): Item being quoted.  
            - **quantity** (int): Quantity requested.  
            - **unit_price** (float): Final unit price after discount.  
            - **discount_applied** (float): Discount fraction (e.g., 0.05).  
            - **total_price** (float): Total computed quote amount.  
            - **currency** (str): Currency code, default "USD".
    """

    discount = 0.05 if quantity > 1000 else 0.0
    total = round(base_price * quantity * (1 - discount), 2)
    return {
        "item_name": item_name,
        "quantity": quantity,
        "unit_price": base_price * (1 - discount),
        "discount_applied": discount,
        "total_price": total,
    }

@tool
def tool_fulfill_order(item_name: str, quantity: int, price: float, date: str) -> Dict[str, Any]:

    """
    Finalize and record a completed sales transaction.

    This tool updates the system database with a new entry in the
    'transactions' table, decreases inventory for the sold item, and
    confirms order completion to the orchestrator.

    Args:
        item_name (str): Product name sold to the customer.  
        quantity (int): Number of units sold.  
        price (float): Unit price charged to the customer.  
        date (str): Transaction date (YYYY-MM-DD).

    Returns:
        Dict[str, Any]: Confirmation payload containing:
            - **transaction_id** (str): Unique identifier for the recorded sale.  
            - **item_name** (str): Product sold.  
            - **quantity** (int): Quantity fulfilled.  
            - **total_amount** (float): Calculated as quantity × price.  
            - **date** (str): Transaction date.  
            - **status** (str): `"confirmed"` if the order was successfully recorded.
    """

    transaction_id = create_transaction(
    item_name=item_name,
    transaction_type="sales",  
    quantity=quantity,
    price=price,
    date=datetime.now(),
    )

    return {"transaction_id": transaction_id, "status": "confirmed"}

@tool
def tool_generate_financial_report(as_of_date: str) -> Dict[str, Any]:
    """
    Generate a comprehensive financial report summarizing the company's status.

    This tool calls the underlying `generate_financial_report()` utility function
    to compute key business metrics as of a specified date. It is used by the
    `AnalyticsAgent` to evaluate financial health, detect trends, and generate
    data-driven insights for decision-making.

    Args:
        as_of_date (str):
            The date (in 'YYYY-MM-DD' format) for which to generate the report.
            This typically corresponds to the date of a customer request or end-of-day snapshot.

    Returns:
        Dict[str, Any]:
            A dictionary containing the following keys:
              - "cash_balance": Current available cash as of the given date.
              - "inventory_value": Total valuation of all current stock.
              - "assets_total": Combined value of cash and inventory.
              - "inventory_breakdown": Itemized list of stock quantities and values.
              - "top_selling_products": List of the five best-selling products.
    """
    return generate_financial_report(as_of_date)


@tool
def tool_supplier_timeline(request_date: str, quantity: int) -> str:
    """
    Estimate supplier delivery date for a restock order.

    This tool interfaces with the `get_supplier_delivery_date()` utility to
    predict when new inventory will arrive from external suppliers. It is
    typically used by the `AnalyticsAgent` or `InventoryAgent` when planning
    restock operations based on forecasted shortages.

    Args:
        request_date (str):
            The date (in 'YYYY-MM-DD' format) when the supplier order is placed.
        quantity (int):
            The number of units being ordered from the supplier.

    Returns:
        str:
            A string representation of the estimated supplier delivery date
            in 'YYYY-MM-DD' format.
    """
    return get_supplier_delivery_date(request_date, quantity)


@tool
def tool_check_inventory_summary() -> Dict[str, Any]:
    """
    Retrieve a full snapshot of the current inventory.

    This tool wraps the `get_all_inventory()` function and returns a summary
    of all items and their current stock levels. It provides the `AnalyticsAgent`
    and `InventoryAgent` with a unified view of inventory status for auditing,
    forecasting, and reorder decision-making.

    Args:
        None

    Returns:
        Dict[str, Any]:
            A dictionary mapping item names to their available quantities as of
            the current date. Example:
            {
                "A4 Glossy Paper": 1200,
                "Cardstock White": 300,
                "Poster Board": 50
            }
    """
    today = datetime.now().strftime("%Y-%m-%d")
    return get_all_inventory(as_of_date=today)

@tool
def tool_trigger_reorder(item_name: str, quantity: int) -> str:
    """
    Trigger a reorder transaction when inventory is low.

    This tool creates a stock replenishment record in the database
    by calling `create_transaction` with the correct 'stock_orders' type.

    Args:
        item_name (str): The specific paper or supply item that needs restocking.
        quantity (int): The number of units to reorder.

    Returns:
        str: Confirmation message with reorder details.
    """

    try:
        today = datetime.now().strftime("%Y-%m-%d")
        price = 0.0  # placeholder cost for stock acquisition
        transaction_id = create_transaction(
            item_name=item_name,
            transaction_type="stock_orders",  
            quantity=quantity,
            price=price,
            date=datetime.now(),
        )

        return f"Reorder placed for {quantity} units of {item_name} (Transaction ID: {transaction_id})"
    except Exception as e:
        return f"Error creating reorder for {item_name}: {e}"

## Agent definitions

class InventoryAgent(ToolCallingAgent):
    """Handles inventory and supplier checks."""
    def __init__(self, model):
        super().__init__(
            tools=[tool_check_inventory, tool_supplier_timeline],
            model=model,
            name="inventory_agent",
            description="""
            You are the Inventory Agent responsible for tracking and managing 
            stock levels for all paper products.

            Your key duties include:
            1. Checking real-time inventory for requested items.
            2. Identifying items that are low or out of stock.
            3. Coordinating with the AnalyticsAgent when replenishment may be needed.

            When responding, focus only on stock availability and related details.
            Do not discuss pricing or delivery timelines — forward those tasks to 
            the QuotingAgent or AnalyticsAgent as appropriate.
            """
        )

class QuotingAgent(ToolCallingAgent):
    """Handles quote generation."""
    def __init__(self, model):
        super().__init__(
            tools=[tool_quote_history, tool_price_quote],
            model=model,
            name="quoting_agent",
            description="""
            You are the Quoting Agent responsible for preparing accurate, 
            competitive, and profitable quotes for customers.

            Your responsibilities include:
            1. Retrieving and analyzing historical quotes to ensure pricing consistency.
            2. Checking current stock availability before finalizing a quote.
            3. Applying bulk discounts or promotions to encourage larger orders.
            4. Providing clear, professional quotes that include item, quantity, 
            unit price, discount (if any), and total cost.

            Be precise, persuasive, and ensure that all quotes align with 
            business rules and available inventory levels.
            """
        )

class TransactionAgent(ToolCallingAgent):
    """Handles order fulfillment and financial booking."""
    def __init__(self, model):
        super().__init__(
            tools=[tool_fulfill_order],
            model=model,
            name="transaction_agent",
            description="""
            You are the Transaction Agent responsible for executing confirmed sales 
            and maintaining accurate financial and inventory records.

            Your tasks include:
            1. Recording confirmed sales transactions in the database.
            2. Updating inventory to reflect sold quantities.
            3. Generating transaction confirmations for the customer.
            4. Reporting financial summaries when requested by the AnalyticsAgent.

            Be concise, reliable, and transactional in your tone. 
            Avoid quoting or negotiating prices — that is the QuotingAgent’s responsibility.
            """
        )

class AnalyticsAgent(ToolCallingAgent):
    """
    The AnalyticsAgent monitors inventory trends, analyzes financial performance,
    and triggers reorder or restocking actions when needed.

    It serves as the analytical backbone of the multi-agent paper supply system,
    supporting operational and decision-making tasks.
    """

    def __init__(self, model):
        super().__init__(
            tools=[
                tool_generate_financial_report,   # analyzes inventory & sales data
                tool_supplier_timeline,     # estimates restock delivery windows
                tool_trigger_reorder              # initiates reorder actions when stock is low
            ],

            model=model,
            name="analytics_agent",
            description="""
            You are the Analytics Agent responsible for monitoring inventory trends,
            analyzing sales and financial data, and recommending reorder actions
            to maintain healthy stock levels.

            Your key responsibilities include:
            1. Detecting low or depleted stock items and suggesting reorder quantities.
            2. Checking supplier delivery timelines to ensure timely replenishment.
            3. Generating summary reports of cash balance, inventory valuation,
            and overall company performance.
            4. Providing actionable insights to the OrchestratorAgent and InventoryAgent
            when attention is required.

            Always respond with clear, data-backed insights that include metrics,
            thresholds, and specific recommendations. Avoid speculative or non-quantitative
            language.
            """
        )

class OrchestratorAgent:
    """
    Orchestrates the specialized agents (Inventory, Quoting, Transaction, Analytics)
    to process each natural language request intelligently.

    Each request runs sequentially (one at a time), but within a request,
    concurrent subtasks (like inventory + quoting) are executed in parallel
    to improve responsiveness.
    """

    def __init__(self, model):
        self.model = model
        self.context = {}
        self.inventory_agent = InventoryAgent(model)
        self.quoting_agent = QuotingAgent(model)
        self.transaction_agent = TransactionAgent(model)
        self.analytics_agent = AnalyticsAgent(model)

    async def safe_run(self, agent, prompt: str) -> str:
        """
        Runs an agent safely in a background thread.
        Always returns a readable string result.
        """
        try:
            result = await asyncio.to_thread(agent.run, prompt)
            if result is None:
                print(f"{agent.__class__.__name__} returned None.")
                return f"{agent.__class__.__name__} returned no output."
            print(f"{agent.__class__.__name__} completed successfully.")
            return str(result)
        except Exception as e:
            print(f"Error executing {agent.__class__.__name__}: {e}")
            return f"{agent.__class__.__name__} failed: {e}"

    async def run(self, message: str) -> str:
        """
        Routes the incoming message to the appropriate set of agents,
        executes concurrent subtasks when appropriate,
        and combines their results into a unified response.
        """
        msg_lower = message.lower()
        self.context["last_request"] = message

        # === Analytics / Reporting ===
        if any(k in msg_lower for k in ["report", "analytics", "reorder", "trend", "summary"]):
            result = await self.safe_run(
                self.analytics_agent,
                f"Generate analytical insights or reorder recommendations. {message}"
            )

            return f"Analytics Summary:\n{result}"

        # === Inventory / Stock Check ===
        elif any(k in msg_lower for k in ["stock", "inventory", "available", "in stock", "supply"]):
            inv_result = await self.safe_run(
                self.inventory_agent,
                f"Check and report current inventory status. {message}"
            )
            # Optionally trigger reorder
            if "low" in inv_result.lower() or "out" in inv_result.lower():
                reorder = await self.safe_run(
                    self.analytics_agent,
                    f"Analyze and trigger restock actions based on: {inv_result}"
                )
                inv_result += f"\n\n⚙️ Triggered Reorder:\n{reorder}"

            return f"Inventory Status:\n{inv_result}"

        # === Quotation / Pricing ===
        elif any(k in msg_lower for k in ["quote", "price", "cost", "estimate", "how much", "order"]):
            inv_task = self.safe_run(
                self.inventory_agent,
                f"Check stock for requested items. {message}"
            )
            quote_task = self.safe_run(
                self.quoting_agent,
                f"Generate a detailed quote for the requested items. {message}"
            )
            inv_result, quote_result = await asyncio.gather(inv_task, quote_task)
            return (
                f"Inventory Check:\n{inv_result}\n\n"
                f"Quote Details:\n{quote_result}"
            )

        # === Transaction / Payment ===
        elif any(k in msg_lower for k in ["confirm", "purchase", "buy", "payment", "transaction"]):
            txn_result = await self.safe_run(
                self.transaction_agent,
                f"Finalize and record this purchase or sales transaction: {message}"
            )
            return f"Transaction Complete:\n{txn_result}"

        # === Default / Fallback ===
        else:
            fallback = await self.safe_run(
                self.quoting_agent,
                f"The request is ambiguous; infer intent and provide a quote or availability update: {message}"
            )

            return f"Default Response:\n{fallback}"

# Non optimized version where Orchestrator agent calls helper agents sequentially

# class OrchestratorAgent(ToolCallingAgent):
#     """Main orchestrator coordinating all sub-agents."""
#     def __init__(self, model):
#         super().__init__(
#             tools=[], model=model, name="orchestrator_agent",
#             description="""
#             You are the Orchestrator Agent for the Paper Supply Management System.
#             Your role is to interpret customer inquiries and coordinate tasks among 
#             specialized agents to ensure smooth and accurate end-to-end operations.

#             You delegate responsibilities as follows:
#             - InventoryAgent for checking stock availability
#             - QuotingAgent for price calculations and discount strategies
#             - TransactionAgent for finalizing confirmed orders
#             - AnalyticsAgent for monitoring trends, generating reports, or triggering restocks

#             You are the single point of contact for all customer communication.
#             Provide professional, concise, and complete responses that integrate results 
#             from other agents. Never expose internal tool calls or intermediate data.
#             Your tone should be courteous, businesslike, and factual.
#             """
#         )

#         self.inventory_agent = InventoryAgent(model)
#         self.quoting_agent = QuotingAgent(model)
#         self.transaction_agent = TransactionAgent(model)
#         self.analytics_agent = AnalyticsAgent(model)

    # def run(self, message: str) -> str:
    #     """
    #     Handle an incoming natural language request by determining its intent
    #     (quote, inventory, transaction, or analytics) and delegating accordingly.

    #     Args:
    #         message (str): Customer's request in natural language.

    #     Returns:
    #         str: System's response after delegation to the correct agent.
    #     """

    #     msg_lower = message.lower()

    #     # === STEP 1: Handle analytics-type requests ===

    #     if any(keyword in msg_lower for keyword in ["report", "analytics", "reorder", "trend", "summary"]):
    #         response = self.analytics_agent.run(
    #             f"Analyze the current financial and inventory data. {message}"
    #         )

    #         return f"📊 Analytics Summary:\n{response}"

    #     # === STEP 2: Handle inventory check requests ===

    #     elif any(keyword in msg_lower for keyword in ["stock", "inventory", "available", "in stock", "supply"]):
    #         response = self.inventory_agent.run(
    #             f"Check and report inventory status for the requested items. {message}"
    #         )
    #         return f"📦 Inventory Check:\n{response}"

    #     # === STEP 3: Handle quotation requests ===

    #     elif any(keyword in msg_lower for keyword in ["quote", "price", "cost", "estimate", "how much", "order"]):
    #         response = self.quoting_agent.run(
    #             f"Generate a detailed quote for this request: {message}"
    #         )
    #         return f"💰 Quote Response:\n{response}"

    #     # === STEP 4: Handle order finalization or payment ===

    #     elif any(keyword in msg_lower for keyword in ["confirm", "purchase", "buy", "payment", "transaction"]):
    #         response = self.transaction_agent.run(
    #             f"Finalize and record a sales transaction based on this request: {message}"
    #         )
    #         return f"🧾 Transaction Complete:\n{response}"

    #     # === STEP 5: Default fallback ===

    #     else:
    #         response = self.quoting_agent.run(
    #             f"The request is ambiguous. Try interpreting it and provide either a quote or availability update: {message}"
    #         )
    #         return f"🤖 Default Response:\n{response}"

    # def handle_quote_request(self, message: str):
    #     # item, qty = "A4 Paper", 1500  # TODO: parse dynamically
    #     # inventory_info = self.inventory_agent.run(f"Check inventory for {item}.")
    #     # quote_info = self.quoting_agent.run(f"Generate quote for {qty} {item}.")
    #     # quote_info = self.quoting_agent.run(f"Generate quote for {qty} {item}.")

    #     response = self.quoting_agent.run(
    #             f"Generate a detailed quote for this request: {message}"
    #         )

    #     # return f"Inventory → {inventory_info}\nQuote → {quote_info}"
    #     return f"💰 Quote Response:\n{response}"

    # def handle_order_request(self, message: str):
    #     # item, qty, price = "A4 Paper", 1500, 0.04
    #     # order_info = self.transaction_agent.run(
    #     #     f"Fulfill order for {qty} {item} at unit price {price}."
    #     # )

    #     response = self.transaction_agent.run(
    #             f"Finalize and record a sales transaction based on this request: {message}"
    #         )

    #     return f"🧾 Transaction Complete:\n{response}"
    #     # return f"Order confirmed → {order_info}"

    # def handle_inventory_inquiry(self, message: str):
    #     response = self.inventory_agent.run(
    #     f"Check inventory and availability for the requested items. {message}")
    
    #     return f"📦 Inventory Check:\n{response}"

# def run_test_scenarios():

#     print("Initializing Database...")
    
#     init_database(db_engine)

#     try:
#         quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
#         quote_requests_sample["request_date"] = pd.to_datetime(
#             quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
#         )
#         quote_requests_sample.dropna(subset=["request_date"], inplace=True)
#         quote_requests_sample = quote_requests_sample.sort_values("request_date")
#     except Exception as e:
#         print(f"FATAL: Error loading test data: {e}")
#         return

#     # Get initial state
#     initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
#     report = generate_financial_report(initial_date)
#     current_cash = report["cash_balance"]
#     current_inventory = report["inventory_value"]

#     ############
#     ############
#     ############
#     # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
#     ############
#     ############
#     ############

#     orchestrator = OrchestratorAgent(model)

#     results = []
#     for idx, row in quote_requests_sample.iterrows():
#         request_date = row["request_date"].strftime("%Y-%m-%d")

#         print(f"\n=== Request {idx + 1} ===")
#         print(f"Context: {row['job']} organizing {row['event']}")
#         print(f"Request Date: {request_date}")
#         print(f"Cash Balance (before request): ${current_cash:.2f}")
#         print(f"Inventory Value (before request): ${current_inventory:.2f}")

#         # === Step 1: Prepare the request ===
#         request_with_date = f"{row['request']} (Date of request: {request_date})"

#         # === Step 2: Use the multi-agent system ===
#         response = asyncio.run(orchestrator.run(request_with_date))

#         # === Step 3: Dynamically recompute financials AFTER processing ===
#         #    This ensures the report reflects all transactions just recorded
#         report = generate_financial_report(datetime.now())
#         current_cash = report["cash_balance"]
#         current_inventory = report["inventory_value"]

#         print(f"Response: {response}")
#         print(f"Updated Cash: ${current_cash:.2f}")
#         print(f"Updated Inventory: ${current_inventory:.2f}")

#         # === Step 4: Log results for CSV ===
#         results.append({
#             "request_id": idx + 1,
#             "request_date": request_date,
#             "cash_balance": current_cash,
#             "inventory_value": current_inventory,
#             "response": response,
#         })

#         time.sleep(1)

#     # Final report
#     final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
#     final_report = generate_financial_report(final_date)
#     print("\n===== FINAL FINANCIAL REPORT =====")
#     print(f"Final Cash: ${final_report['cash_balance']:.2f}")
#     print(f"Final Inventory: ${final_report['inventory_value']:.2f}")


#     pd.DataFrame(results).to_csv("test_results.csv", index=False)
#     return results

## Final Optimized Version with Concurrency

def run_test_scenarios():
    """
    Executes the quote_requests_sample.csv dataset sequentially.
    Each request is handled by the OrchestratorAgent, which internally
    runs concurrent subtasks (inventory + quoting).
    """
    print("Initializing Database...")
    init_database(db_engine)

    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Initial financial snapshot
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    orchestrator = OrchestratorAgent(model)
    results = []

    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")
        print(f"\n=== Request {idx + 1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance (before request): ${current_cash:.2f}")
        print(f"Inventory Value (before request): ${current_inventory:.2f}")

        # Prepare the input message
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        # Run orchestrator for this request
        response = asyncio.run(orchestrator.run(request_with_date))

        # Refresh financials after processing
        report = generate_financial_report(datetime.now())
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        # Append result
        results.append({
            "request_id": idx + 1,
            "request_date": request_date,
            "cash_balance": current_cash,
            "inventory_value": current_inventory,
            "response": response,
        })

        # Optional pacing for clarity
        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    print("\n Results saved to test_results.csv")
    return results

if __name__ == "__main__":
    results = run_test_scenarios()