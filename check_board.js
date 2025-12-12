// Add this debug script (save as check_board.js)
const { MongoClient } = require('mongodb');
require('dotenv').config();

async function checkBoard() {
  const client = new MongoClient(process.env.MONGO_URI);
  await client.connect();
  
  const collection = client.db('TictactoeRAG').collection('tictactoe_strategies');
  
  // Your query's board state
  const boardArray = [1, -1, 0, 1, 0, -1, 1, 1, -1, 1, 0];
  
  const doc = await collection.findOne({ board_state: boardArray });
  console.log('Found:', doc ? 'YES ✅' : 'NO ❌');
  
  if (!doc) {
    console.log('\nSearching for similar boards...');
    const similar = await collection.find({
      'board_state.6': 1,
      'board_state.7': 1
    }).limit(3).toArray();
    console.log(`Found ${similar.length} similar positions`);
  }
  
  await client.close();
}

checkBoard();