/// <reference types="vite/client" />

declare module 'react-cytoscapejs' {
  import type React from 'react';
  import type cytoscape from 'cytoscape';

  export interface CytoscapeComponentProps {
    elements: cytoscape.ElementDefinition[];
    stylesheet?: cytoscape.StylesheetJson | cytoscape.StylesheetJsonBlock[];
    style?: React.CSSProperties;
    className?: string;
    cy?: (cy: cytoscape.Core) => void;
    layout?: cytoscape.LayoutOptions;
  }

  const CytoscapeComponent: React.FC<CytoscapeComponentProps>;
  export default CytoscapeComponent;
}
