const path = require('path');

/**
 * Autolink react-native-forest from the repository root (one level up), using
 * its own react-native.config.js and codegenConfig, exactly as an installed
 * package would be linked.
 */
module.exports = {
  dependencies: {
    'react-native-forest': {
      root: path.join(__dirname, '..'),
    },
  },
};
