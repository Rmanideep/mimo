export interface GlobeMarker {
  id: string;
  name: string;
  lat: number;
  lon: number;
}

export interface RealisticGlobeProps {
  markers: GlobeMarker[];
  focusMarkerId?: string | null;
  onSelectMarker: (id: string) => void;
}
