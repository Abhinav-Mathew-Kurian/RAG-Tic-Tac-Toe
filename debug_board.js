// debug_board.js - Verify what board state you're querying for

require('dotenv').config();
const { MongoClient } = require('mongodb');

const MONGO_URI = process.env.MONGO_URI;
const DB_NAME = 'TictactoeRAG';
const COLLECTION_NAME = 'tictactoe_strategies';

async function debugBoard(boardQuery) {
    console.log(`\n=== Debugging Board Query ===`);
    console.log(`Input: "${boardQuery}"\n`);
    
    // Let's manually interpret "XOX OXX O"
    // Assuming this means:
    // Row 1: X O X
    // Row 2: O X X  
    // Row 3: O ? ?  (only 8 chars given, need 9)
    
    console.log("Possible interpretations:");
    console.log("\n1. If the last 2 positions are empty:");
    console.log("   X O X");
    console.log("   O X X");
    console.log("   O _ _");
    const board1 = [1, -1, 0, 1, -1, 1, 1, 0, 0];
    console.log(`   Array: [${board1.join(', ')}]`);
    
    console.log("\n2. If position 2 is empty (common pattern):");
    console.log("   X O _");
    console.log("   O X X");
    console.log("   O _ _");
    const board2 = [1, -1, 0, -1, 1, 1, -1, 0, 0];
    console.log(`   Array: [${board2.join(', ')}]`);
    
    console.log("\n3. If the spaces are BETWEEN cells (XOX = X O X):");
    console.log("   X _ O");
    console.log("   X _ O");
    console.log("   X X O");
    const board3 = [1, 0, -1, 1, 0, -1, 1, 1, -1];
    console.log(`   Array: [${board3.join(', ')}]`);
    
    // Now let's check which of these exists in the database
    const client = new MongoClient(MONGO_URI);
    await client.connect();
    const collection = client.db(DB_NAME).collection(COLLECTION_NAME);
    
    console.log("\n=== Checking Database ===");
    
    for (let i = 0; i < 3; i++) {
        const testBoard = i === 0 ? board1 : i === 1 ? board2 : board3;
        const doc = await collection.findOne({ board_state: testBoard });
        
        if (doc) {
            console.log(`✅ Interpretation ${i + 1} EXISTS in database!`);
            console.log(`   Board: [${testBoard.join(', ')}]`);
            console.log(`   Optimal move: ${doc.optimal_move_index}`);
            console.log(`   Strategy: ${doc.strategy_text.substring(0, 100)}...`);
        } else {
            console.log(`❌ Interpretation ${i + 1} NOT FOUND`);
        }
    }
    
    await client.close();
    
    console.log("\n=== Recommendation ===");
    console.log("Use one of these formats for clarity:");
    console.log('  node query_rag.js "XO_OXX_O__"  (underscore = empty)');
    console.log('  node query_rag.js "XO.OXX.O.."  (dot = empty)');
    console.log('  node query_rag.js "XO0OXX0O00"  (zero = empty)');
}

const query = process.argv[2] || "XOX OXX O";
debugBoard(query).catch(console.error);